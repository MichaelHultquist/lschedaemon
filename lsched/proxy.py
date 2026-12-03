"""Request-level scheduling: an Ollama-compatible proxy in front of the model server.

Process-level scheduling needs agents that honour lsched's contract (heartbeat, checkpoint, SIGUSR1). Real agent
frameworks do not. Pointing such an agent at this proxy instead of Ollama (one base URL, no code change) lets lsched
schedule at the granularity the model server actually works at, the request:

  * every generate / chat / embed request is queued with a class (header `X-Lsched-Class`, a client-name mapping, or
    the default class) and admitted in priority order (class, then age);
  * admission uses the same ledger as jobs: a request for a model that is not resident needs room, an idle model that
    conflicts with it (Ledger.conflicts) is unloaded first, a busy one makes it wait;
  * a lower-class request never overtakes a higher-class one that is blocked, unless it needs no load, evicts nothing
    and does not conflict with it; a request that has waited `max_wait_s` is served first (no starvation);
  * an idle model that a higher class used less than `hold_s` ago is not evicted for a lower-class request (anti-thrash);
  * when the blockers are preemptible background JOBS of the same daemon, they are asked to yield (SIGUSR1), exactly
    as for a job; requests themselves are never cut off mid-stream (agents cannot replay half an answer), so a
    short request finishes and the next one waits: that is the unit of lost work, instead of a whole item;
  * a client that goes away while queued leaves the queue; one that goes away mid-stream closes the upstream
    connection, which makes Ollama stop generating.

Requests the proxy cannot account for (no model, CPU-only `num_gpu 0`, model larger than the card, unknown size) are
passed through unchanged. Everything else (/api/tags, /api/ps, /api/pull, ...) is passed through.
Status: GET /lsched/status (JSON), GET /lsched/metrics (Prometheus text).
"""
from __future__ import annotations

import http.client
import json
import select
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import urlparse

from .policy import Config, _find_victims
from .spec import CLASS_BASE, CLASSES, JobSpec

MANAGED = {"/api/generate", "/api/chat", "/api/embed", "/api/embeddings",
           "/v1/chat/completions", "/v1/completions", "/v1/embeddings"}
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "host", "content-length"}
KV_ALLOWANCE_MB = 500          # added to a model's file size when no measured VRAM size is known (14B: +440, nemo: +400)


class Request:
    def __init__(self, rid: int, cls: str, model: str, mb: int, now: float, estimated: bool):
        self.id, self.cls, self.model, self.mb, self.t0, self.estimated = rid, cls, model, mb, now, estimated
        self.spec = JobSpec(name=f"req{-rid}", command=["-"], cls=cls, cpus=0, ram_mb=0, model=model,
                            model_vram_mb=mb, max_wall_s=1e9)
        self.granted = False
        self.abandoned = False
        self.wait_s = 0.0
        self.cold = False
        self.preempt_asked = False
        self.loaded = False          # its model's first response bytes have arrived (the barrier below is lifted)
        self.unloads: list = []      # models evicted for this request; unloaded off the lock before it is forwarded
        self.gated_at: Optional[float] = None    # first held back because an interactive request was answering


class Gate:
    def __init__(self, ledger, lock, adapter, store=None, cfg: Optional[Config] = None, daemon=None, clock=time.time,
                 sizes: Optional[dict] = None, hold_s: float = 5.0, max_wait_s: float = 120.0,
                 max_queue_s: float = 600.0, default_class: str = "service", class_map: Optional[dict] = None,
                 protect_interactive: bool = False):
        self._loading: dict = {}      # model evicted for a cold request -> (request id, since): not re-admitted until that one is loaded
        self.ledger, self.lock, self.adapter, self.store = ledger, lock, adapter, store
        self.cfg, self.daemon, self.clock = cfg or Config(), daemon, clock
        self.cond = threading.Condition(lock)
        self.sizes = {ledger._n(m): int(mb) for m, mb in (sizes or {}).items()}
        self.hold_s, self.max_wait_s, self.max_queue_s = hold_s, max_wait_s, max_queue_s
        self.default_class, self.class_map = default_class, {k.lower(): v for k, v in (class_map or {}).items()}
        # While an interactive request is being answered, a NEW background request waits (up to max_wait_s): two requests
        # generating at once on one GPU each run about 3x slower (measured: a 120-token chat answer took 4.7 s alone and
        # 13.6 s beside three batch agents). Requests already running are not touched.
        self.protect_interactive = protect_interactive
        self.waiting: list = []
        self.inflight: dict = {}
        self.last_cls: dict = {}                   # normalised model -> class of its latest user
        self._seq = 0
        self._tags: Optional[dict] = None
        self.waits = deque(maxlen=500)             # (class, wait seconds)
        self.counts = {"admitted": 0, "queued": 0, "timeouts": 0, "abandoned": 0, "passthrough": 0,
                       "evictions": 0, "preempt_asks": 0, "protect_held": 0, "drained": 0}

    # -- classification -----------------------------------------------------------------------------------------
    def classify(self, headers) -> Optional[str]:
        c = headers.get("X-Lsched-Class")
        if c:
            c = c.strip().lower()
            return c if c in CLASSES else None
        for key in ("X-Lsched-Client", "User-Agent"):
            v = (headers.get(key) or "").lower()
            for pat, cls in self.class_map.items():
                if pat in v:
                    return cls
        return self.default_class

    def size_of(self, model: str) -> tuple:
        """(MB, estimated?) or (None, False) when unknown. Measured sizes win; then what the ledger saw loaded; then the
        file size plus an allowance."""
        n = self.ledger._n(model)
        if n in self.sizes:
            return self.sizes[n], False
        for ms in self.ledger.models.values():
            for k, m in ms.items():
                if self.ledger._n(k) == n:
                    return int(m["mb"]), False
        if self._tags is None:
            try:
                self._tags = {self.ledger._n(t["name"]): int(t.get("size", 0) / 1048576) for t in self.adapter.tags()}
            except Exception:  # noqa: BLE001
                self._tags = {}
        if self._tags.get(n):
            return self._tags[n] + KV_ALLOWANCE_MB, True
        return None, False

    # -- admission ----------------------------------------------------------------------------------------------
    def submit(self, cls: str, model: str) -> Optional[Request]:
        """Queue a request. None = not accountable here, pass it through."""
        with self.lock:
            mb, est = self.size_of(model)
            biggest = max((g for g in self.ledger.gpu_total.values()), default=0)
            if not mb or not biggest or mb + self.ledger.model_overhead > biggest:
                self.counts["passthrough"] += 1
                return None
            self._seq += 1
            r = Request(-self._seq, cls, self.ledger.canon(model) if self.ledger.resident(model) else self.ledger._n(model),
                        mb, self.clock(), est)
            self.waiting.append(r)
            self.counts["queued"] += 1
            self._dispatch()
            return r

    def wait(self, r: Request, alive=lambda: True) -> bool:
        with self.lock:
            while not r.granted:
                now = self.clock()
                if not alive():
                    self._drop(r, "abandoned")
                    return False
                if now - r.t0 > self.max_queue_s:
                    self._drop(r, "timeouts")
                    return False
                if self.daemon is not None and self.daemon.mode == "drain":
                    self._drop(r, "drained")               # not admitted before the drain: refused like a new request,
                    return False                           # so the daemon can exit as soon as the running ones finish
                self._dispatch()
                if r.granted:
                    break
                self.cond.wait(0.2)
            return True

    def settle(self, r: Request) -> None:
        """Called by the request's own thread, NOT under the lock: free the room it was admitted into.

        The unloads are slow on a real server (seconds for a 7 GB model); doing them here keeps every other
        request and the scheduler tick moving meanwhile. Its own model is included: a model unloaded a moment
        ago for someone else must be gone before this request loads it again.
        """
        if self.daemon is not None:
            self.daemon.settle_unloads(list(r.unloads) + [r.model])
        elif self.adapter is not None:
            for name in r.unloads:
                try:
                    self.adapter.unload(name)
                except Exception:  # noqa: BLE001 - a flaky server must not stop admission
                    pass

    def finish(self, r: Request) -> None:
        with self.lock:
            for k in [k for k, (rid, _) in self._loading.items() if rid == r.id]:
                del self._loading[k]
            if r.id in self.inflight:
                del self.inflight[r.id]
                self.ledger.release(r.id, self.clock())
                self.last_cls[r.model] = r.cls
                self._dispatch()
                self.cond.notify_all()

    def poke(self) -> None:
        with self.lock:
            if self.waiting:
                self._dispatch()
            self.cond.notify_all()

    def _drop(self, r: Request, why: str) -> None:
        r.abandoned = True
        if r in self.waiting:
            self.waiting.remove(r)
        self.counts[why] += 1
        self._dispatch()
        self.cond.notify_all()

    def _prio(self, r: Request, now: float) -> float:
        age = now - r.t0
        if age >= self.max_wait_s:
            return 1e6 - r.id                      # starved: served first (oldest first)
        return CLASS_BASE[r.cls] + min(age * self.cfg.age_rate, self.cfg.age_cap)

    def _held(self, pl, r: Request, now: float) -> bool:
        """Would admitting `r` evict an idle model that a higher class used a moment ago?"""
        if self.hold_s <= 0:
            return False
        for gi, name in pl.evict:
            m = self.ledger.models[gi].get(name)
            used_by = self.last_cls.get(self.ledger._n(name))
            if (m is not None and used_by is not None and CLASS_BASE[used_by] > CLASS_BASE[r.cls]
                    and now - m["last_used"] < self.hold_s):
                return True
        return False

    BARRIER_S = 120.0

    def _barrier(self, r: Request, now: float) -> bool:
        """True while `r`'s model was evicted for a cold request that has not started answering yet.

        The server loads models in the order requests reach it, and it cannot unload a model that is busy. Without
        this, the agents of the evicted model send their next request at once, the server loads (and keeps busy)
        that model first, and the evicting request's model never gets room: measured on the laptop, a chat request
        stuck for 600 s behind two back-to-back batch agents on the 7B it had just evicted.
        """
        ent = self._loading.get(self.ledger._n(r.model))
        if ent is None:
            return False
        rid, since = ent
        if now - since > self.BARRIER_S or not any(x.id == rid for x in self.inflight.values()):
            self._loading.pop(self.ledger._n(r.model), None)
            return False
        return True

    def loaded(self, r: Request) -> None:
        """The request's model has started answering: requests held back by its evictions may go."""
        with self.lock:
            if r.loaded:
                return
            r.loaded = True
            for k in [k for k, (rid, _) in self._loading.items() if rid == r.id]:
                del self._loading[k]
            self._dispatch()
            self.cond.notify_all()

    def _protected(self, r: Request, now: float) -> bool:
        """True while `r` (a background request) must wait because an interactive request is being answered.

        Gives way to the starvation bound like the hold does, so a steady stream of chats cannot stop the batch work for
        ever. Only requests that are answering count: an interactive request still waiting for room cannot be slowed by
        a request that is not running, and this way the gate can never wait on a request that is itself waiting.
        """
        if not self.protect_interactive or r.cls != "background" or now - r.t0 >= self.max_wait_s:
            return False
        return any(x.cls == "interactive" for x in self.inflight.values())

    def _keeps_busy(self, r: Request, b: Request) -> bool:
        """Would letting `r` run keep `b` waiting? True when `b` can only start once `r`'s model is gone.

        Back-to-back requests to resident models otherwise keep them busy for ever (two batch agents
        cover each other's gaps), and the higher class that needs their room, a chat on a big model,
        never gets to evict them. Asks: if every model were idle, would `b` have to evict `r`'s?
        """
        n = self.ledger._n(r.model)
        if self.ledger._n(b.model) == n:
            return False
        led = self.ledger.clone()
        for ms in led.models.values():
            for m in ms.values():
                m["refs"] = 0
        pl = led.plan(b.spec)
        return pl is not None and any(led._n(name) == n for _, name in pl.evict)

    def _dispatch(self) -> None:
        if self.daemon is not None and self.daemon.paused:
            return                                          # `lschedaemon pause` / `drain`: nothing new is admitted
        now = self.clock()
        blocked: list = []
        for r in sorted(self.waiting, key=lambda x: (-self._prio(x, now), x.t0, x.id)):
            pl = self.ledger.plan(r.spec)
            if self._barrier(r, now):
                continue                                       # its model was just evicted for a request still loading
            if self._protected(r, now):
                if r.gated_at is None:
                    r.gated_at = now
                    self.counts["protect_held"] += 1
                continue                                       # waits on purpose and blocks nobody (like a held request)
            starved = now - r.t0 >= self.max_wait_s            # the hold gives way to the starvation bound
            held = pl is not None and not starved and self._held(pl, r, now)
            overtakes = [b for b in blocked if self._prio(b, now) > self._prio(r, now)]
            if overtakes and (pl is None or held or not pl.warm or pl.evict
                              or any(frozenset((self.ledger._n(r.model), self.ledger._n(b.model))) in self.ledger.conflicts
                                     for b in overtakes)
                              or any(CLASS_BASE[b.cls] > CLASS_BASE[r.cls] and self._keeps_busy(r, b)
                                     for b in overtakes)):
                if pl is None or not pl.warm:                    # a held request waits on purpose: it blocks nobody
                    blocked.append(r)
                continue
            if pl is None or held:
                if pl is None:
                    blocked.append(r)
                    self._ask_jobs_to_yield(r, now)
                continue
            self._admit(r, pl, now)

    def _admit(self, r: Request, pl, now: float) -> None:
        for gi, name in pl.evict:
            self.counts["evictions"] += 1
            if self.store:
                self.store.audit("MODEL_EVICT", None, {"gpu": gi, "model": name, "for_request": r.model, "class": r.cls}, now)
                if self.daemon is not None:
                    self.daemon.note_pinned_eviction(gi, name, f"request for {r.model}", now)
            r.unloads.append(name)
            self._loading[self.ledger._n(name)] = (r.id, now)
            if self.daemon is not None:
                self.daemon.defer_unload(name, f"evicted for {r.cls} request", now)
        self.ledger.commit(r.id, r.spec, pl, now)
        if not pl.warm and self.daemon is not None:
            self.daemon._load_ts[self.ledger._n(r.model)] = now
        r.granted, r.cold, r.wait_s = True, not pl.warm, now - r.t0
        self.waiting.remove(r)
        self.inflight[r.id] = r
        self.counts["admitted"] += 1
        self.waits.append((r.cls, r.wait_s))
        if self.daemon is not None:
            self.daemon.note_wait(r.cls, r.model, r.wait_s)
        if self.store and (r.wait_s > 1.0 or r.cold or pl.evict or r.gated_at is not None):
            detail = {"class": r.cls, "model": r.model, "wait_s": round(r.wait_s, 2),
                      "cold": r.cold, "evicted": [n for _, n in pl.evict], "size_estimated": r.estimated}
            if r.gated_at is not None:
                detail["protect_held_s"] = round(now - r.gated_at, 2)
            self.store.audit("REQ_ADMIT", None, detail, now)
        self.cond.notify_all()

    def _ask_jobs_to_yield(self, r: Request, now: float) -> None:
        """Blocked by preemptible background JOBS of this daemon? Ask the fewest that would make room to yield."""
        if self.daemon is None or r.preempt_asked or r.cls == "background":
            return
        virt = self.ledger.clone()
        for jid, a in list(virt.allocs.items()):
            if a.preempting:
                virt.release(jid, now)
        running = [lv.job for lv in self.daemon.live.values()]

        class _Pseudo:                                  # _find_victims only reads .spec
            spec = r.spec
        victims = _find_victims(_Pseudo, virt, running, now, self.cfg, CLASS_BASE[r.cls])
        if not victims:
            return
        r.preempt_asked = True
        for v in victims:
            if self.daemon.preempt(v, f"request:{r.cls}:{r.model}", now):
                self.counts["preempt_asks"] += 1

    # -- reporting ----------------------------------------------------------------------------------------------
    def status(self) -> dict:
        with self.lock:
            now = self.clock()
            per = {}
            for cls, w in self.waits:
                d = per.setdefault(cls, [])
                d.append(w)
            stats = {}
            for cls, ws in per.items():
                ws = sorted(ws)
                stats[cls] = {"n": len(ws), "mean_wait_s": round(sum(ws) / len(ws), 3),
                              "p90_wait_s": round(ws[min(len(ws) - 1, int(0.9 * len(ws)))], 3),
                              "max_wait_s": round(ws[-1], 3)}
            return {"counts": dict(self.counts),
                    "waiting": [{"class": r.cls, "model": r.model, "waited_s": round(now - r.t0, 2)} for r in self.waiting],
                    "inflight": [{"class": r.cls, "model": r.model} for r in self.inflight.values()],
                    "wait_stats": stats, "resources": self.ledger.snapshot()}

    def metrics(self) -> str:
        s = self.status()
        out = []
        for k, v in s["counts"].items():
            out.append(f"lsched_proxy_{k}_total {v}")
        out.append(f"lsched_proxy_waiting {len(s['waiting'])}")
        out.append(f"lsched_proxy_inflight {len(s['inflight'])}")
        for cls, st in s["wait_stats"].items():
            out.append(f'lsched_proxy_wait_seconds{{class="{cls}",stat="p90"}} {st["p90_wait_s"]}')
            out.append(f'lsched_proxy_wait_seconds{{class="{cls}",stat="max"}} {st["max_wait_s"]}')
        for g in s["resources"]["gpus"]:
            out.append(f'lsched_gpu_used_mb{{gpu="{g["index"]}"}} {g["used_mb"]}')
            out.append(f'lsched_gpu_total_mb{{gpu="{g["index"]}"}} {g["total_mb"]}')
        return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------------- HTTP layer
class Proxy:
    """HTTP front end for a Gate. `upstream` is the Ollama base URL."""

    def __init__(self, gate: Gate, upstream: str, host: str = "127.0.0.1", port: int = 11435):
        u = urlparse(upstream if "://" in upstream else "http://" + upstream)
        self.gate, self.up_host, self.up_port = gate, u.hostname, u.port or 11434
        proxy = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _alive(self) -> bool:
                try:
                    r, _, _ = select.select([self.connection], [], [], 0)
                    return not (r and self.connection.recv(1, socket.MSG_PEEK) == b"")
                except (OSError, ValueError):
                    return False

            def _send_json(self, obj, code=200, extra=None):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Connection", "close")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(b)
                self.close_connection = True

            def _body(self) -> bytes:
                n = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(n) if n else b""

            def do_GET(self):
                if self.path.split("?")[0] == "/lsched/health":
                    h = proxy.gate.daemon.health() if proxy.gate.daemon is not None else {"ok": True}
                    return self._send_json(h, 200 if h["ok"] else 503)
                if self.path.split("?")[0] == "/lsched/status":
                    return self._send_json(proxy.gate.status())
                if self.path.split("?")[0] == "/lsched/metrics":
                    b = proxy.gate.metrics().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4")
                    self.send_header("Content-Length", str(len(b)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(b)
                    self.close_connection = True
                    return
                self._forward(b"")

            def do_DELETE(self):
                self._forward(self._body())

            def do_HEAD(self):
                # the `ollama` command sends HEAD / before every command to see whether the server is up
                self._forward(b"")

            def do_POST(self):
                body = self._body()
                path = self.path.split("?")[0]
                if path not in MANAGED:
                    return self._forward(body)
                try:
                    req = json.loads(body or b"{}")
                    model = req.get("model")
                except ValueError:
                    return self._forward(body)
                opts = req.get("options") or {}
                if not model or opts.get("num_gpu") == 0:         # no model, or a deliberate CPU-only model: no VRAM
                    proxy.gate.counts["passthrough"] += 1
                    return self._forward(body)
                cls = proxy.gate.classify(self.headers)
                if cls is None:
                    return self._send_json({"error": f"X-Lsched-Class must be one of {list(CLASSES)}"}, 400)
                if proxy.gate.daemon is not None and proxy.gate.daemon.mode == "drain":
                    return self._send_json({"error": "lsched: draining for a restart, retry later"}, 503, {"Retry-After": "30"})
                r = proxy.gate.submit(cls, model)
                if r is None:
                    return self._forward(body)
                if not proxy.gate.wait(r, self._alive):
                    if r.abandoned and not self._alive():
                        return
                    if proxy.gate.daemon is not None and proxy.gate.daemon.mode == "drain":
                        return self._send_json({"error": "lsched: draining for a restart, retry later"}, 503, {"Retry-After": "30"})
                    return self._send_json({"error": "lsched: queued too long, retry later"}, 503, {"Retry-After": "5"})
                try:
                    proxy.gate.settle(r)
                    self._forward(body, {"X-Lsched-Class": cls, "X-Lsched-Wait": f"{r.wait_s:.3f}",
                                         "X-Lsched-Cold": "1" if r.cold else "0"}, on_headers=lambda: proxy.gate.loaded(r))
                finally:
                    proxy.gate.finish(r)

            def _forward(self, body: bytes, extra: Optional[dict] = None, on_headers=None):
                conn = http.client.HTTPConnection(proxy.up_host, proxy.up_port, timeout=900)
                try:
                    hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
                    conn.request(self.command, self.path, body=body or None, headers=hdrs)
                    resp = conn.getresponse()
                    if on_headers is not None:
                        on_headers()
                    self.send_response(resp.status)
                    clen = resp.getheader("Content-Length")
                    for k, v in resp.getheaders():
                        if k.lower() not in HOP and k.lower() not in ("server", "date"):   # send_response already adds these
                            self.send_header(k, v)
                    for k, v in (extra or {}).items():
                        self.send_header(k, v)
                    self.send_header("Connection", "close")
                    chunked = clen is None
                    if chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                    else:
                        self.send_header("Content-Length", clen)
                    self.end_headers()
                    while True:
                        data = resp.read1(8192)
                        if not data:
                            break
                        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n" if chunked else data)
                        self.wfile.flush()
                    if chunked:
                        self.wfile.write(b"0\r\n\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass                                   # the client left: closing upstream stops the generation
                except (OSError, http.client.HTTPException) as e:
                    if proxy.gate.daemon is not None and hasattr(proxy.gate.daemon, "note_upstream_error"):
                        proxy.gate.daemon.note_upstream_error()
                    try:
                        self._send_json({"error": f"lsched proxy: upstream: {e}"}, 502)
                    except OSError:
                        pass
                finally:
                    conn.close()
                    self.close_connection = True

        self.server = ThreadingHTTPServer((host, port), H)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> "Proxy":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
