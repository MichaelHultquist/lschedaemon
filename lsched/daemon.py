"""The scheduler daemon: one tick = monitor -> enforce -> reap -> schedule -> launch.

Enforcement checks per running job, every tick:
  wall clock, RAM (RSS from /proc), VRAM (as reported by the job), token and
  tool-call budgets, no-progress ("stuck") and lost-heartbeat detection.
Preemption is cooperative: SIGUSR1 -> job checkpoints and exits 75 -> requeued
with its checkpoint; if it doesn't exit within grace_s it is SIGKILLed (still
requeued, resuming from its last periodic checkpoint).
"""
from __future__ import annotations

import json
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import calibration, runner
from . import inventory as inv_mod
from .inventory import Inventory
from .ledger import Ledger
from .policy import Config, running_priority, schedule
from .spec import (CANCELLED, COMPLETED, FAILED, KILLED, PENDING, RUNNING,
                   TERMINAL)
from .store import Job, Store


@dataclass
class Live:
    job: Job
    proc: object
    pgid: int
    start: float
    last_acct: float
    last_prog_val: float = -1.0
    last_tokens: int = -1
    last_prog_ts: float = 0.0
    preempt_deadline: Optional[float] = None
    grace_eff: float = 0.0       # grace actually allowed for the current preemption (>= spec.grace_s)
    hint: Optional[tuple] = None     # (heartbeat ts, seconds-to-next-safe-yield) as last reported by the agent
    kill_reason: Optional[str] = None
    peak_ram: float = 0.0
    peak_vram: float = 0.0
    prog0: float = 0.0           # progress at attempt start (resumed jobs begin part-way)
    prog_hist: list = field(default_factory=list)   # (ts, progress) whenever progress rose; last 64 kept
    paused_at: Optional[float] = None    # set while frozen (SIGSTOP) to let an interactive job have the GPU
    paused_total: float = 0.0            # seconds spent frozen, not counted against the wall limit
    resumed_at: float = 0.0              # last thaw: the stuck / heartbeat clocks restart from here
    pause_blocked: bool = False          # hit pause_max_s in this interactive stretch: not frozen again until it ends


class Daemon:
    def __init__(self, home, cfg: Optional[Config] = None, backend: str = "process",
                 clock=time.time, adapter=None):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        (self.home / "jobs").mkdir(exist_ok=True)
        self.cfg = cfg or Config()
        self.backend = backend
        self.clock = clock
        self.adapter = adapter          # optional model-server adapter (e.g. Ollama)
        self.inv = Inventory.load(self.home / "inventory.json")
        self.store = Store(self.home / "lsched.db")
        self.ledger = Ledger(self.inv, self.cfg.model_overhead_mb, vram_reserve_mb=self.cfg.vram_reserve_mb)
        self.vram_probe = inv_mod.gpu_used_mb          # replaceable in tests
        self._external_hist: dict = {}
        self.lock = threading.RLock()       # the proxy thread shares the ledger with the tick loop
        self.proxy = None
        self._preloaded: dict = {}          # v17.5: normalised model -> {model, num_ctx, keep_alive, mb} for startup preloads
        self._refresh_at = 0.0
        self._refresh_thread = None
        self._unl: dict = {}          # model -> pending/running unload (see defer_unload)
        self._unl_grace: dict = {}    # model -> until when /api/ps listing it is expected, not 'foreign'
        self._ps_errors = 0
        self._ps_ok_ts = 0.0               # last time the model server answered /api/ps
        self._upstream_err_ts = 0.0        # last time the proxy could not reach it
        self._after_outage = False         # the next reconcile follows a stretch when the server did not answer
        self.mode = ""                # operator control: '' | 'pause' | 'drain' (set with `lschedaemon pause|drain|resume`)
        self._tune_seen = None
        self._tune_restored = False
        self._alert_last: dict = {}
        self._last_tick_ts = time.time()
        self._maint_at = self.clock() + self.cfg.maintenance_every_s
        self._load_ts: dict = {}            # normalised model -> when this daemon last loaded / adopted it
        self.learned: list = [(a, b, 0.0) for a, b in calibration.load_learned(self.home)]
        for a, b, _ in self.learned:
            self.ledger.add_conflict(a, b)
        self._preempt_for: dict = {}        # victim job id -> the waiting job it was preempted for
        self._fence: dict = {}              # requeued victim -> (beneficiary job id, expires): not restartable before then
        self._last_reconcile = float("-inf")
        self._overcommit_seen: set = set()
        self._ram_over_seen = False
        self._offload_seen: dict = {}
        self.live: dict = {}
        self._preempting: set = set()
        self.stop = False
        self.paused = False
        self._recover()

    # ------------------------------------------------------------------ util
    def _job_dir(self, jid: int) -> Path:
        return self.home / "jobs" / str(jid)

    def _recover(self) -> None:
        """After a daemon restart, jobs still marked RUNNING lost their parent;
        requeue them (their checkpoint, if any, is still on disk)."""
        if self.store.get_meta("control") == "drain":
            # a drain asks THE RUNNING daemon to finish and exit; left in the database it would make the next daemon
            # (the restarted one) drain and exit at once
            self.store.set_meta("control", None)
            self.store.audit("CONTROL", None, {"mode": "run", "was": "drain", "why": "stale drain cleared at start"}, self.clock())
        for j in self.store.list([RUNNING]):
            if j.pid:
                runner.kill_group(j.pid)
            self.store.update(j.id, state=PENDING, pid=None, alloc=None,
                              reason="daemon restart", requeues=j.requeues + 1)
            self.store.audit("RECOVER", j.id, {"action": "requeued after daemon restart"},
                             self.clock())

    # ------------------------------------------------------------------ tick
    def tick(self) -> None:
        self._last_tick_ts = time.time()
        pre = self._reconcile_fetch(self.clock()) or False   # talks to the model server: never under the lock
        with self.lock:
            self._tick(pre)
        self.flush_unloads()
        if self.proxy is not None:
            self.proxy.poke()

    def _tick(self, pre=None) -> None:               # pre: False = nothing to reconcile this tick
        now = self.clock()
        self._operator(now)
        self._handle_cancels(now)
        self._monitor(now)
        if self.proxy is not None:
            # a job that just exited (e.g. yielded to a request) frees room: the waiting request takes it before
            # _schedule below can hand it straight back to the job's requeued self
            self.proxy.poke()
        for gi, name in self.ledger.expire_models(now, self.cfg.model_ttl_s):
            self.store.audit("MODEL_EXPIRE", None, {"gpu": gi, "model": name}, now)
            self.defer_unload(name, "ttl", now)
        self._reconcile(now, pre)
        if not self.paused:
            self._schedule(now)
        self._pause_control(now)
        self._write_state(now)
        self._refresh_preloaded(now)
        self._maintain(now)

    # -- operator controls, health, alerts, housekeeping ---------------------------------------------------------
    def _operator(self, now: float) -> None:
        """Apply what `lschedaemon pause|resume|drain|tune` wrote to the database (no network admin surface to protect)."""
        mode = self.store.get_meta("control", "") or ""
        if mode not in ("", "pause", "drain"):
            mode = ""
        if mode != self.mode:
            self.store.audit("CONTROL", None, {"mode": mode or "run", "was": self.mode or "run"}, now)
            self.mode = mode
        self.paused = mode in ("pause", "drain")
        tune = self.store.get_meta("tune")
        if tune != self._tune_seen:
            self._tune_seen = tune
            if tune and self.proxy is not None:
                try:
                    vals = json.loads(tune)
                    for key in ("hold_s", "max_wait_s", "max_queue_s"):
                        if vals.get(key) is not None:
                            setattr(self.proxy, key, float(vals[key]))
                    if vals.get("protect_interactive") is not None:
                        self.proxy.protect_interactive = bool(vals["protect_interactive"])
                    first = not self._tune_restored
                    self._tune_restored = True
                    self.store.audit("TUNE", None, {**vals, **({"restored": True} if first else {})}, now)
                    if first:                          # a setting left by an earlier `lschedaemon tune` overrides the start-up flags: say so
                        print(f"lsched: restored operator settings from the database: {json.dumps(vals)} "
                              f"(they override the matching start-up flags; `lschedaemon tune --reset` clears them)", flush=True)
                except (ValueError, TypeError) as e:
                    self.store.audit("ADAPTER_ERROR", None, {"op": "tune", "error": str(e)[:200]}, now)
        if self.mode == "drain" and not self.live and not self.store.list([RUNNING]):
            busy = self.proxy is not None and (self.proxy.inflight or self.proxy.waiting)
            if not busy:
                self.store.audit("DRAINED", None, {}, now)
                self.store.set_meta("control", None)      # done: the next start must not drain again
                self.stop = True

    def health(self) -> dict:
        """For `GET /lsched/health` and `lschedaemon health`: ok = the tick loop is alive and the model server answers."""
        age = time.time() - self._last_tick_ts
        stale = age > max(30.0, 20 * self.cfg.tick_s)
        # two failed polls (about 10 s) or a proxied request that could not connect since the last good poll; a poll
        # that merely times out once is not enough
        recent_proxy_fail = self._upstream_err_ts > self._ps_ok_ts and time.time() - self._upstream_err_ts < 30.0
        server_bad = self.adapter is not None and (self._ps_errors >= 2 or recent_proxy_fail)
        return {"ok": not stale and not server_bad, "tick_age_s": round(age, 2), "model_server_errors": self._ps_errors,
                "mode": self.mode or "run", "stale": stale}

    def note_upstream_error(self) -> None:
        """The proxy could not reach the model server (called from its request threads)."""
        self._upstream_err_ts = time.time()

    def alert(self, kind: str, detail: dict) -> None:
        """Audit an alert and, if cfg.alert_cmd is set, run it; at most one per kind per cfg.alert_every_s."""
        now = time.time()
        if now - self._alert_last.get(kind, -1e18) < self.cfg.alert_every_s:
            return
        self._alert_last[kind] = now
        try:
            self.store.audit("ALERT", None, {"kind": kind, **detail}, self.clock())
        except Exception:  # noqa: BLE001
            pass
        if not self.cfg.alert_cmd:
            return
        import shlex
        import subprocess
        try:
            env = {**os.environ, "LSCHED_ALERT_KIND": kind, "LSCHED_ALERT_JSON": json.dumps(detail, default=str)}
            proc = subprocess.Popen(shlex.split(self.cfg.alert_cmd), env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            threading.Timer(30.0, lambda: proc.poll() is None and proc.kill()).start()      # an alert hook must not hang
        except (OSError, ValueError) as e:
            self.store.audit("ADAPTER_ERROR", None, {"op": "alert_cmd", "error": str(e)[:200]}, self.clock())

    def note_wait(self, cls: str, model: str, wait_s: float) -> None:
        if wait_s >= self.cfg.alert_wait_s:
            self.alert("slow_request", {"class": cls, "model": model, "wait_s": round(wait_s, 1)})

    def _maintain(self, now: float) -> None:
        """Hourly: archive and prune old audit rows, check the chain (newest rows), alert if it is broken."""
        if now < self._maint_at:
            return
        self._maint_at = now + self.cfg.maintenance_every_s
        days = self.cfg.audit_retention_days
        if days and days > 0:
            n = self.store.prune_audit(time.time() - days * 86400.0, self.home / "audit-archive")
            if n:
                self.store.audit("AUDIT_PRUNED", None, {"rows": n, "older_than_days": days,
                                                         "archive": str(self.home / "audit-archive")}, now)
        ok, bad = self.store.verify_audit(last=100000)
        if not ok:
            self.alert("audit_chain_broken", {"first_bad_row": bad})

    def set_conflicts(self, pairs) -> int:
        """Install model pairs that must not share a GPU (from `lschedaemon calibrate`). Returns how many are new.
        A pair is (a, b), blocked in both orders, or (a, b, newcomer): only loading `newcomer` next to the other is."""
        with self.lock:
            return sum(self.ledger.add_conflict(*p) for p in pairs)

    def preload(self, items, num_ctx: int = 4096, wait: bool = False, keep_alive=-1, timeout: float = 300.0):
        """Load models into the server before any job asks for them, so the first chat / router call does not pay the
        cold start (measured on the laptop: 9-25 s for the first chat, 14-15 s for the first router call).

        `items` is [(model, size_mb or None)], loaded one after another in this order (order matters: a 14B loaded
        first keeps a 7B beside it, but an idle 7B is dropped when the 14B comes after it, so list the big model
        first). Each model is recorded in the ledger as an idle, pinned resident before the load starts, so jobs
        planned meanwhile see it as warm. Pinned means: no idle TTL, evicted last, and never reserved against a job
        that needs the room. A model that would not fit, or would evict something, is skipped and audited. With
        `wait=False` the loads run on a thread; with `wait=True` this returns the results [(model, status)].
        `num_ctx` must equal what the agents ask for: a different value makes the server reload the model.
        keep_alive=-1 keeps it loaded on the server until the daemon or a request says otherwise (a request that sets
        its own keep_alive overrides it)."""
        if self.adapter is None:
            raise RuntimeError("preload needs a model-server adapter (--ollama)")
        results: list = []

        def work() -> None:
            for model, mb in items:
                now = self.clock()
                with self.lock:
                    if mb:
                        ok, why = self.ledger.reserve_idle(model, int(mb), now, loading_for=timeout)
                    else:        # size unknown: reconcile adopts it after the load; pin it by name meanwhile
                        self.ledger.pin(model)
                        ok, why = True, "size unknown, adopted from the server after loading"
                    if not ok:
                        self.store.audit("PRELOAD_SKIPPED", None, {"model": model, "why": why}, now)
                        results.append((model, "skipped: " + why))
                        continue
                    blocker = self._pending_job_needing_room(model)
                    if blocker is not None:
                        msg = (f"queued job #{blocker[0]} ({blocker[1]}) cannot run beside {model}: it would be evicted as soon as "
                               "that job starts, so this preload is wasted")
                        self.store.audit("PRELOAD_WARNING", None, {"model": model, "job": blocker[0], "why": msg}, now)
                        results.append((model, "warning: " + msg))
                        print("lsched WARNING: " + msg, flush=True)
                t = time.monotonic()
                try:
                    self.adapter.load(model, num_ctx, keep_alive=keep_alive, timeout=timeout)
                except Exception as e:  # noqa: BLE001 - a failed preload must not stop the daemon
                    with self.lock:
                        self.ledger.drop_idle(model)
                        self.store.audit("PRELOAD_FAILED", None, {"model": model, "error": str(e)[:200]}, self.clock())
                    results.append((model, "failed: " + str(e)[:80]))
                    continue
                with self.lock:
                    self.ledger.loaded(model)
                    self._load_ts[self.ledger._n(model)] = self.clock()
                    self.store.audit("MODEL_PRELOAD", None, {"model": model, "mb": mb, "num_ctx": num_ctx,
                                                             "load_s": round(time.monotonic() - t, 2)}, self.clock())
                    self._preloaded[self.ledger._n(model)] = {"model": model, "num_ctx": num_ctx, "keep_alive": keep_alive,
                                                              "mb": mb or self._ledger_mb(model)}
                results.append((model, "loaded"))

        if wait:
            work()
            return results
        th = threading.Thread(target=work, name="lsched-preload", daemon=True)
        th.start()
        return th

    def _ledger_mb(self, model: str):
        n = self.ledger._n(model)
        for ms in self.ledger.models.values():
            for k, m in ms.items():
                if self.ledger._n(k) == n:
                    return m.get("mb")
        return None

    def _pending_job_needing_room(self, model: str):
        """(job id, its model) of a PENDING job that could only start by evicting the pinned `model`, else None.
        Called with the lock held. Checks each job against the ledger as it is now, with `model` idle and resident."""
        n = self.ledger._n(model)
        for j in self.store.list([PENDING]):
            sp = j.spec
            if not sp.model or not getattr(sp, "needs_gpu", True) or self.ledger._n(sp.model) == n:
                continue
            try:
                pl = self.ledger.plan(sp)
            except Exception:  # noqa: BLE001 - a warning must never break preload
                continue
            if pl is not None and any(self.ledger._n(x) == n for _, x in pl.evict):
                return j.id, sp.model
        return None

    def note_pinned_eviction(self, gi: int, name: str, by: str, now: float) -> None:
        """A preloaded (pinned) model is being evicted to make room: audit it so a wasted preload is visible."""
        if self.ledger.is_pinned(name):
            self.store.audit("PRELOAD_EVICTED", None, {"gpu": gi, "model": name, "by": by}, now)

    def _refresh_preloaded(self, now: float) -> None:
        """Every cfg.preload_refresh_s: re-assert keep_alive on resident preloaded models (an agent request that carried its
        own keep_alive would otherwise let them unload), and reload one that was lost if it fits without evicting anything
        and no job is waiting. Never evicts. The server calls run on a thread, off the lock. Called with the lock held."""
        every = self.cfg.preload_refresh_s
        if not self._preloaded or every <= 0 or self.adapter is None or now < self._refresh_at:
            return
        if self._refresh_thread is not None and self._refresh_thread.is_alive():
            return
        self._refresh_at = now + every
        todo = []
        idle_queue = not self.store.list([PENDING])
        for n, rec in self._preloaded.items():
            if any(self.ledger._n(k) == n for ms in self.ledger.models.values() for k in ms):
                todo.append((rec, "refresh"))
            elif idle_queue and rec.get("mb"):
                ok, _ = self.ledger.reserve_idle(rec["model"], int(rec["mb"]), now, loading_for=300.0)
                if ok:
                    todo.append((rec, "reload"))
        if not todo:
            return

        def work() -> None:
            for rec, kind in todo:
                t = time.monotonic()
                if kind == "refresh":
                    # Evictions (job starts, proxy admissions, TTL) unload models under this same lock. The load request
                    # that re-asserts keep_alive must therefore also run under it, and only while the ledger still holds
                    # the model: outside the lock a refresh could land just after an eviction's unload and cancel it (the
                    # server would keep the model that lsched just asked it to free). The call is a no-op on a loaded
                    # model, so a short timeout keeps the lock hold brief.
                    with self.lock:
                        n = self.ledger._n(rec["model"])
                        held = [m for ms in self.ledger.models.values() for k, m in ms.items() if self.ledger._n(k) == n]
                        if not held or any(m["refs"] > 0 for m in held):
                            continue            # gone, or in use (its requests reset keep_alive; a refresh would queue behind them)
                        try:
                            self.adapter.load(rec["model"], rec["num_ctx"], keep_alive=rec["keep_alive"], timeout=2.0)
                            self.store.audit("PRELOAD_REFRESH", None, {"model": rec["model"],
                                                                       "took_s": round(time.monotonic() - t, 2)}, self.clock())
                        except Exception as e:  # noqa: BLE001
                            self.store.audit("ADAPTER_ERROR", None, {"op": "preload_refresh", "model": rec["model"],
                                                                      "error": str(e)[:200]}, self.clock())
                    continue
                try:
                    self.adapter.load(rec["model"], rec["num_ctx"], keep_alive=rec["keep_alive"], timeout=300.0)
                except Exception as e:  # noqa: BLE001
                    with self.lock:
                        self.ledger.drop_idle(rec["model"])
                        self.store.audit("ADAPTER_ERROR", None, {"op": "preload_reload", "model": rec["model"],
                                                                  "error": str(e)[:200]}, self.clock())
                    continue
                with self.lock:
                    self.ledger.loaded(rec["model"])
                    self.store.audit("MODEL_PRELOAD", None, {"model": rec["model"], "mb": rec.get("mb"),
                                                             "num_ctx": rec["num_ctx"], "reload": True,
                                                             "load_s": round(time.monotonic() - t, 2)}, self.clock())

        self._refresh_thread = threading.Thread(target=work, name="lsched-preload-refresh", daemon=True)
        self._refresh_thread.start()

    def _watch_external(self, server: dict, now: float) -> None:
        """VRAM taken by programs other than the model server (a browser, a game, the desktop) is unavailable to every
        model. Estimate it per GPU as nvidia-smi's used memory minus what the server reports plus a CUDA context per
        model; use the minimum of the last three samples so a model that is loading does not look like an intruder.
        Only a difference of external_min_mb or more counts. Opt-in and not validated on real hardware."""
        for gi in self.ledger.gpu_total:
            used = self.vram_probe(gi)
            if used is None:
                continue
            ours = sum(server.values()) + self.cfg.model_overhead_mb * len(server)
            h = self._external_hist.setdefault(gi, [])
            h.append(max(0, used - ours))
            del h[:-3]
            ext = min(h) if len(h) == 3 else self.ledger.external[gi]
            ext = ext if ext >= self.cfg.external_min_mb else 0
            if abs(ext - self.ledger.external[gi]) >= 128 or (ext == 0) != (self.ledger.external[gi] == 0):
                self.store.audit("EXTERNAL_VRAM", None, {"gpu": gi, "from_mb": self.ledger.external[gi], "to_mb": int(ext)}, now)
                self.ledger.set_external(gi, ext)

    def _learn_from_gone(self, gone: list, last_used: dict, now: float) -> None:
        """The server dropped idle models the ledger still listed. Ollama's own keep-alive is minutes and the ledger's
        TTL is shorter, so a model that vanished soon after its last use was most likely evicted to make room for
        a model loaded since then; if exactly one such model exists, remember the pair as a conflict (only with
        cfg.learn_conflicts, which is off by default: Ollama also drops small idle models as collateral when a big model loads,
        and blaming the single newcomer then blocks an innocent pair). Otherwise the event is only audited."""
        for name, gi in gone:
            used = last_used.get(name, 0.0)
            if now - used > max(self.cfg.learn_window_s, 3 * (self.cfg.reconcile_every_s or 5.0)):
                continue                                # long idle: more likely its keep-alive ran out
            newer = [m for m in self.ledger.models.get(gi, {})
                     if self._load_ts.get(self.ledger._n(m), -1.0) >= used - 1.0
                     and now - self._load_ts.get(self.ledger._n(m), -1e9) <= self.cfg.learn_window_s]
            if len(newer) == 1 and self.cfg.learn_conflicts:
                other = newer[0]
                if self.ledger.add_conflict(name, other):
                    self.learned.append((name, other, now))
                    calibration.save_learned(self.home, self.learned)
                    self.store.audit("CONFLICT_LEARNED", None, {"models": sorted([name, other]), "gpu": gi,
                                     "note": "the server dropped an idle model soon after the other was loaded; "
                                             "they will no longer be placed together"}, now)
            else:
                self.store.audit("EVICTION_SUSPECTED", None, {"model": name, "gpu": gi, "candidates": newer}, now)

    def _unload(self, model: str, why: str, now: float) -> None:
        """Make a ledger eviction real: tell the model server to free the VRAM."""
        if self.adapter is None:
            return
        try:
            self.adapter.unload(model)
            self.store.audit("ADAPTER_UNLOAD", None, {"model": model, "why": why}, now)
        except Exception as e:  # noqa: BLE001 - a flaky server must not stop scheduling
            self.store.audit("ADAPTER_ERROR", None, {"op": "unload", "model": model,
                                                      "error": str(e)[:200]}, now)

    # -- unloads that do not hold the lock ----------------------------------------------------------------------
    def defer_unload(self, model: str, why: str, now: float) -> None:
        """Record that `model` must be unloaded; the HTTP call happens later, off the lock (caller holds the lock).

        The ledger entry is already gone, so the room is booked for whoever evicted it. A request that evicts a
        model waits for its unload in `settle_unloads` before it is forwarded; leftovers go out via `flush_unloads`.
        """
        if self.adapter is None:
            return
        n = self.ledger._n(model)
        if n not in self._unl:
            self._unl[n] = {"model": model, "why": why, "state": "pending", "ev": threading.Event(), "t": now}

    def _claim_unload(self, n: str):
        with self.lock:
            u = self._unl.get(n)
            if u is not None and u["state"] == "pending":
                u["state"] = "running"
                return u, True
            return u, False

    def _do_unload(self, n: str, u: dict) -> None:
        t0 = time.monotonic()
        err = None
        try:
            self.adapter.unload(u["model"])
            self._wait_gone(u["model"])
        except Exception as e:  # noqa: BLE001 - a flaky server must not stop scheduling
            err = e
        took = round(time.monotonic() - t0, 2)
        with self.lock:
            now = self.clock()
            if err is None:
                self.store.audit("ADAPTER_UNLOAD", None, {"model": u["model"], "why": u["why"], "took_s": took}, now)
            else:
                self.store.audit("ADAPTER_ERROR", None, {"op": "unload", "model": u["model"], "took_s": took,
                                                          "error": str(err)[:200]}, now)
            self._unl.pop(n, None)
            self._unl_grace[n] = now + self.cfg.unload_grace_s
            u["ev"].set()
        if self.proxy is not None:
            self.proxy.poke()

    def _wait_gone(self, model: str, max_s: float = 8.0) -> None:
        """The server answers an unload at once but frees the model a moment later (or not at all if a request for it
        arrives first). Wait until /api/ps no longer lists it, so the next load really finds the room free."""
        if not hasattr(self.adapter, "loaded_mb"):
            return
        n = self.ledger._n(model)
        end = time.monotonic() + max_s
        while time.monotonic() < end:
            try:
                if not any(self.ledger._n(k) == n for k in self.adapter.loaded_mb()):
                    return
            except Exception:  # noqa: BLE001 - /api/ps can time out; the unload itself was sent
                return
            time.sleep(0.25)

    def settle_unloads(self, names, timeout: float = 45.0) -> None:
        """Wait (without the lock) until the unloads of `names` are done, running those nobody has started."""
        for name in names:
            n = self.ledger._n(name)
            u, mine = self._claim_unload(n)
            if u is None:
                continue
            if mine:
                self._do_unload(n, u)
            else:
                u["ev"].wait(timeout)

    def flush_unloads(self) -> None:
        """Start every unload nobody is waiting for on a helper thread."""
        with self.lock:
            todo = [(n, u) for n, u in self._unl.items() if u["state"] == "pending"]
            for _, u in todo:
                u["state"] = "running"
        if todo:
            def work():
                for n, u in todo:
                    self._do_unload(n, u)
            threading.Thread(target=work, name="lsched-unload", daemon=True).start()

    def _reconcile_fetch(self, now: float):
        """Ask the model server what is loaded. Off the lock: /api/ps can take seconds, or time out."""
        every = self.cfg.reconcile_every_s
        if (self.adapter is None or every is None or not hasattr(self.adapter, "loaded_mb")
                or now - self._last_reconcile < every):
            return None
        self._last_reconcile = now
        try:
            server = self.adapter.loaded_mb()
        except Exception as e:  # noqa: BLE001
            self._ps_errors += 1
            if self._ps_errors == 5:
                self.alert("server_unreachable", {"consecutive_errors": self._ps_errors, "error": str(e)[:200]})
            if self._ps_errors in (1, 10) or self._ps_errors % 100 == 0:     # not one audit row per timeout
                with self.lock:
                    self.store.audit("ADAPTER_ERROR", None, {"op": "loaded_mb", "error": str(e)[:200],
                                                              "consecutive": self._ps_errors}, now)
            return None
        if self._ps_errors > 0:
            self._after_outage = True       # models missing now were lost with the server, not evicted by a newcomer
        self._ps_errors = 0
        self._ps_ok_ts = time.time()
        spill = {}
        if hasattr(self.adapter, "partial_offload"):
            try:
                spill = self.adapter.partial_offload()
            except Exception:  # noqa: BLE001 - purely informational
                spill = {}
        return server, spill

    def _reconcile(self, now: float, pre=None) -> None:
        """Correct the ledger from what the model server says is really loaded."""
        if pre is None:
            pre = self._reconcile_fetch(now)
        if not pre:
            return
        server, spill = pre
        # a model being (or just) unloaded is still listed for a few seconds: not a foreign model
        for n in [n for n, until in self._unl_grace.items() if until <= now and n not in self._unl]:
            del self._unl_grace[n]
        skip = {self.ledger._n(n) for n in self._unl} | set(self._unl_grace)
        if skip:      # (only models the ledger does not hold: one that came back, e.g. a cold request, is real)
            server = {k: v for k, v in server.items() if self.ledger._n(k) not in skip or self.ledger.resident(k)}
        if hasattr(self.adapter, "partial_offload"):
            for name, pct in spill.items():
                if self._offload_seen.get(name) != pct:
                    self._offload_seen[name] = pct
                    self.store.audit("MODEL_PARTIAL_OFFLOAD", None,
                                     {"model": name, "percent_on_gpu": pct,
                                      "note": "part of this model runs on the CPU; expect much lower speed"}, now)
            for name in [n for n in self._offload_seen if n not in spill]:
                del self._offload_seen[name]
        if self.cfg.watch_external_vram:
            self._watch_external(server, now)
        over_now, ram_over, gone = set(), False, []
        last_used = {n: m["last_used"] for ms in self.ledger.models.values() for n, m in ms.items()}
        for ev in self.ledger.reconcile(server, now, adopt=self.cfg.reconcile_adopt):
            kind = ev[0]
            if kind == "GONE":
                gone.append((ev[1], ev[2]))
            elif kind == "ADOPT":
                self._load_ts[self.ledger._n(ev[1])] = now
            if kind == "OVERCOMMIT":
                over_now.add(ev[1])
                if ev[1] not in self._overcommit_seen:
                    self.store.audit("LEDGER_OVERCOMMIT", None,
                                     {"gpu": ev[1], "used_mb": ev[2], "total_mb": ev[3]}, now)
            elif kind == "RESIZE":
                self.store.audit("LEDGER_RESIZE", None, {"model": ev[1], "gpu": ev[2],
                                                         "declared_mb": ev[3], "server_mb": ev[4]}, now)
            elif kind == "RAM_OVERCOMMIT":
                if not self._ram_over_seen:
                    self.store.audit("LEDGER_RAM_OVERCOMMIT", None, {"used_mb": ev[1], "total_mb": ev[2]}, now)
                ram_over = True
            else:   # GONE / ADOPT
                self.store.audit("LEDGER_" + kind, None, {"model": ev[1], "gpu": ev[2], "mb": ev[3]}, now)
        self._overcommit_seen = over_now
        self._ram_over_seen = ram_over
        if gone and self._after_outage:
            self.store.audit("MODEL_SERVER_RESTARTED", None,
                             {"models_gone": sorted(n for n, _ in gone),
                              "note": "the model server answered again after an outage and no longer has these models "
                                      "loaded (it restarted); not an eviction"}, now)
        elif gone:
            self._learn_from_gone(gone, last_used, now)
        self._after_outage = False

    # --------------------------------------------------------------- cancels
    def _handle_cancels(self, now: float) -> None:
        for j in self.store.list([PENDING, RUNNING]):
            if not j.cancel_req:
                continue
            if j.state == PENDING:
                self.store.update(j.id, state=CANCELLED, end_ts=now, reason="cancelled")
                self.store.audit("CANCEL", j.id, {"was": "PENDING"}, now)
            elif j.id in self.live:
                self._kill(self.live[j.id], "cancelled", now)

    # --------------------------------------------------------------- monitor
    def _kill(self, lv: Live, reason: str, now: float) -> None:
        if lv.kill_reason is None:
            lv.kill_reason = reason
            self.store.audit("KILL", lv.job.id, {"reason": reason}, now)
        runner.kill_group(lv.pgid)

    def _monitor(self, now: float) -> None:
        cfg = self.cfg
        for jid, lv in list(self.live.items()):
            spec = lv.job.spec
            rc = lv.proc.poll()
            rss, cpu_s = runner.proc_stats(lv.pgid)
            hb = runner.read_heartbeat(self._job_dir(jid))
            lv.peak_ram = max(lv.peak_ram, rss)

            # usage accounting for fair-share
            dt = max(0.0, now - lv.last_acct)
            lv.last_acct = now
            cost = (spec.cpus + cfg.gpu_cost_weight *
                    (spec.vram_mb + spec.model_vram_mb) / 1024.0) * dt
            self.store.add_usage(spec.user, cost, now, cfg.usage_halflife_s)

            fields = {"peak_ram_mb": lv.peak_ram, "run_seconds": now - lv.start}
            if cpu_s:
                fields["cpu_seconds"] = max(cpu_s, lv.job.cpu_seconds)
            if hb:
                vram = float(hb.get("vram_mb") or 0)
                lv.peak_vram = max(lv.peak_vram, vram)
                y = hb.get("yield_in_s")
                lv.hint = (float(hb.get("ts", now)), float(y)) if y is not None else None
                prog, tok = float(hb.get("progress", 0)), int(hb.get("tokens", 0))
                if prog > max(lv.last_prog_val, lv.prog0) + 1e-9:
                    lv.prog_hist.append((now, prog))
                    del lv.prog_hist[:-64]
                if prog > lv.last_prog_val or tok > lv.last_tokens:
                    lv.last_prog_ts = now
                lv.last_prog_val, lv.last_tokens = prog, tok
                fields.update(progress=prog, tokens=tok,
                              tool_calls=int(hb.get("tool_calls", 0)),
                              peak_vram_mb=lv.peak_vram)
            self.store.update(jid, **fields)

            if rc is not None:
                self._reap(lv, rc, now)
                continue
            if lv.kill_reason:
                continue
            self._enforce(lv, rss, hb, now)

            if lv.preempt_deadline and now >= lv.preempt_deadline and not lv.kill_reason:
                self.store.audit("PREEMPT_TIMEOUT", jid, {"grace_s": spec.grace_s, "grace_effective_s": round(lv.grace_eff, 2)}, now)
                runner.kill_group(lv.pgid)
                lv.preempt_deadline = None

    def _enforce(self, lv: Live, rss: float, hb: Optional[dict], now: float) -> None:
        spec, tol = lv.job.spec, 1 + self.cfg.tolerance
        if lv.paused_at is not None:        # frozen on purpose: no progress, heartbeat or wall time can be held against it
            return
        if now - lv.start - lv.paused_total > spec.max_wall_s:
            return self._kill(lv, f"wall_limit>{spec.max_wall_s:.0f}s", now)
        if rss > spec.ram_mb * tol:
            return self._kill(lv, f"ram {rss:.0f}MB>{spec.ram_mb}MB", now)
        if spec.vram_mb and lv.peak_vram > spec.vram_mb * tol:
            return self._kill(lv, f"vram {lv.peak_vram:.0f}MB>{spec.vram_mb}MB", now)
        if hb:
            if spec.max_tokens is not None and hb.get("tokens", 0) > spec.max_tokens:
                return self._kill(lv, f"tokens {hb['tokens']}>{spec.max_tokens}", now)
            if spec.max_tool_calls is not None and hb.get("tool_calls", 0) > spec.max_tool_calls:
                return self._kill(lv, f"tool_calls {hb['tool_calls']}>{spec.max_tool_calls}", now)
        if spec.stuck_after_s and now - max(lv.last_prog_ts, lv.start, lv.resumed_at) > spec.stuck_after_s:
            return self._kill(lv, f"stuck: no progress for {spec.stuck_after_s:.0f}s", now)
        if spec.hb_timeout_s:
            last = max(hb["ts"] if hb and hb.get("ts", 0) >= lv.start else lv.start, lv.resumed_at)
            if now - last > spec.hb_timeout_s:
                return self._kill(lv, f"heartbeat lost for {spec.hb_timeout_s:.0f}s", now)

    def _reap(self, lv: Live, rc: int, now: float) -> None:
        job, spec = lv.job, lv.job.spec
        self.ledger.release(job.id, now)
        self.live.pop(job.id, None)
        alloc_preempting = lv.preempt_deadline is not None or lv.job.id in self._preempting
        self._preempting.discard(job.id)
        if lv.kill_reason or rc == 0:
            self._preempt_for.pop(job.id, None)
        base = {"exit_code": rc, "pid": None, "alloc": None, "run_seconds": now - lv.start}
        info = {"rc": rc, "peak_ram_mb": round(lv.peak_ram, 1),
                "peak_vram_mb": round(lv.peak_vram, 1), "run_s": round(now - lv.start, 2)}
        if lv.kill_reason == "cancelled":
            self.store.update(job.id, state=CANCELLED, end_ts=now, reason="cancelled", **base)
            self.store.audit("END", job.id, {"state": CANCELLED, **info}, now)
        elif lv.kill_reason:
            self.store.update(job.id, state=KILLED, end_ts=now, reason=lv.kill_reason, **base)
            self.store.audit("END", job.id, {"state": KILLED, "reason": lv.kill_reason, **info}, now)
        elif rc == 0:
            self.store.update(job.id, state=COMPLETED, end_ts=now, progress=1.0, **base)
            self.store.audit("END", job.id, {"state": COMPLETED, **info}, now)
        elif alloc_preempting:
            n = job.requeues + 1
            if n > spec.max_requeues:
                self.store.update(job.id, state=FAILED, end_ts=now, requeues=n,
                                  reason="max_requeues exceeded", **base)
                self.store.audit("END", job.id, {"state": FAILED, "reason": "max_requeues", **info}, now)
            else:
                self.store.update(job.id, state=PENDING, requeues=n, start_ts=None,
                                  reason="preempted", **base)
                ben = self._preempt_for.pop(job.id, None)
                if ben is not None and self.cfg.fence_max_s > 0:
                    self._fence[job.id] = (ben, now + self.cfg.fence_max_s)
                self.store.audit("REQUEUE", job.id, {"requeues": n, **({"held_for": ben} if ben is not None and self.cfg.fence_max_s > 0 else {}), **info}, now)
        else:
            self.store.update(job.id, state=FAILED, end_ts=now, reason=f"exit code {rc}", **base)
            self.store.audit("END", job.id, {"state": FAILED, **info}, now)

    # -------------------------------------------------------------- schedule
    def _eligible(self, now: float) -> list:
        out = []
        for j in self.store.list([PENDING]):
            if j.cancel_req:
                continue
            bad = None
            for dep in j.spec.depends_on:
                d = self.store.get(dep)
                if d is None or d.state in (FAILED, KILLED, CANCELLED):
                    bad = f"dependency #{dep} {'missing' if d is None else d.state}"
                    break
                if d.state != COMPLETED:
                    bad = ""
                    break
            if bad is None and self._fenced(j, now):
                continue
            if bad is None:
                out.append(j)
            elif bad:
                self.store.update(j.id, state=FAILED, end_ts=now, reason=bad)
                self.store.audit("END", j.id, {"state": FAILED, "reason": bad}, now)
        return out

    def _fenced(self, j, now: float) -> bool:
        """Was `j` preempted for a job that has not started yet? Then it stays back: restarting it would give the room
        straight back to it, the waiting job would preempt it again, and the cycle burns the requeue limit."""
        f = self._fence.get(j.id)
        if f is None:
            return False
        ben, until = f
        b = self.store.get(ben)
        if now >= until or b is None or b.state != PENDING or b.cancel_req:
            self._fence.pop(j.id, None)
            return False
        self.store.update(j.id, note=f"held until #{ben} has started")
        return True

    def _schedule(self, now: float) -> None:
        pending = self._eligible(now)
        running = [lv.job for lv in self.live.values()]
        for lv in self.live.values():       # refresh start_ts (victim ordering) and progress (ETAs)
            lv.job.start_ts = lv.start
            lv.job.prog0 = lv.prog0
            lv.job.prog_hist = lv.prog_hist
            if lv.last_prog_val >= 0:
                lv.job.progress = lv.last_prog_val
        usage = self.store.usage(now, self.cfg.usage_halflife_s)
        plan = schedule(pending, running, self.ledger, now, usage, self.cfg)

        for victim, for_job in plan.preempts:
            self.preempt(victim, for_job, now)

        for job, pl, backfilled in plan.starts:
            self._start(job, pl, backfilled, now)

        leaving = self._leaving_text(now)
        for jid in {j.id for j in pending}:
            note = plan.waiting.get(jid)
            if jid in plan.eta:
                note = f"{note}; {self._eta_text(plan, jid, now)}"
            elif leaving and note and (note.startswith("waiting for preemption") or note.startswith("reserved; waiting")):
                note = f"{note} ({leaving})"
            self.store.update(jid, note=note)

    def preempt(self, victim: int, for_job, now: float) -> bool:
        """Ask a running job to give its resources back (SIGUSR1, then SIGKILL after the grace). `for_job` is a job id,
        or a label such as "request:interactive" when the proxy needs the room. False if it was already leaving."""
        lv = self.live.get(victim)
        if lv is None or lv.preempt_deadline is not None:
            return False
        if lv.paused_at is not None:        # a frozen process cannot see SIGUSR1: thaw it first
            self._resume(lv, now, "preempted")
        self.ledger.allocs[victim].preempting = True
        self._preempting.add(victim)
        if isinstance(for_job, int) and for_job > 0:
            self._preempt_for[victim] = for_job
        grace = lv.job.spec.grace_s
        rem = self._yield_remaining(lv, now)
        lv.grace_eff = grace if rem is None else max(grace, min(rem + self.cfg.drain_margin_s, self.cfg.drain_max_s))
        lv.preempt_deadline = now + lv.grace_eff
        runner.signal_group(lv.pgid, signal.SIGUSR1)
        self.store.audit("PREEMPT", victim, {"for_job": for_job, "grace_s": grace,
                                              "yield_in_s": None if rem is None else round(rem, 2),
                                              "grace_effective_s": round(lv.grace_eff, 2)}, now)
        return True

    # ----------------------------------------------------------- compute pause
    def _pause_control(self, now: float) -> None:
        """Memory is not the only thing an interactive job needs: while it loads its model and produces its first
        tokens, a lower-class job that shares the GPU and keeps decoding slows it down (measured: a resident 7B tagger
        added 5-15 s to a 14B chat model's first token even though both fitted in VRAM). So, per GPU: while an
        interactive job with a model runs, freeze every lower-class, preemptible model job on the same GPU (SIGSTOP -
        no cooperation needed, VRAM stays allocated so nothing reloads) and thaw it (SIGCONT) when the interactive job
        has ended. A frozen job stops issuing new requests; a request already in flight at the model server still
        finishes (fine for short items). Off by default (cfg.pause_coresident)."""
        if not self.cfg.pause_coresident:
            return
        active = {}                              # gpu -> (job id, running priority) of an interactive job using it
        for jid, lv in self.live.items():
            a = self.ledger.allocs.get(jid)
            if (lv.job.spec.cls == "interactive" and lv.job.spec.model and a is not None and a.gpu is not None
                    and not a.preempting and not lv.kill_reason):
                active.setdefault(a.gpu, (jid, running_priority(lv.job)))
        for jid, lv in list(self.live.items()):
            a = self.ledger.allocs.get(jid)
            if a is None or lv.kill_reason:
                continue
            spec, want = lv.job.spec, None
            if (spec.model and spec.preemptible and a.gpu in active and not a.preempting
                    and lv.preempt_deadline is None and jid != active[a.gpu][0]
                    and running_priority(lv.job) + self.cfg.preempt_margin <= active[a.gpu][1]):
                want = active[a.gpu][0]
            if want is None:
                lv.pause_blocked = False
                if lv.paused_at is not None:
                    self._resume(lv, now, "interactive job finished")
            elif lv.paused_at is None:
                if not lv.pause_blocked:
                    self._pause(lv, want, now)
            elif now - lv.paused_at >= self.cfg.pause_max_s:
                self._resume(lv, now, f"pause cap {self.cfg.pause_max_s:.0f}s")
                lv.pause_blocked = True

    def _pause(self, lv: Live, for_job: int, now: float) -> None:
        runner.signal_group(lv.pgid, signal.SIGSTOP)
        lv.paused_at = now
        self.store.audit("PAUSE", lv.job.id, {"for_job": for_job}, now)
        self.store.update(lv.job.id, note=f"paused while interactive #{for_job} has the GPU")

    def _resume(self, lv: Live, now: float, why: str) -> None:
        runner.signal_group(lv.pgid, signal.SIGCONT)
        dur = now - (lv.paused_at if lv.paused_at is not None else now)
        lv.paused_total += dur
        lv.paused_at = None
        lv.resumed_at = now
        lv.last_prog_ts = now
        self.store.audit("RESUME", lv.job.id, {"paused_s": round(dur, 2), "why": why}, now)
        self.store.update(lv.job.id, note=None)

    def _yield_remaining(self, lv: Live, now: float) -> Optional[float]:
        """Seconds until the agent's next safe stopping point, from its last heartbeat; None if unknown or stale."""
        if not self.cfg.use_yield_hint or lv.hint is None:
            return None
        ts, val = lv.hint
        age = max(0.0, now - ts)
        return None if age > self.cfg.hint_stale_s else max(0.0, val - age)

    def _leaving_text(self, now: float) -> str:
        parts = []
        for jid, lv in sorted(self.live.items()):
            if lv.preempt_deadline is None:
                continue
            rem = self._yield_remaining(lv, now)
            stop = max(0.0, lv.preempt_deadline - now)
            parts.append(f"#{jid} " + (f"expected to yield in ~{rem:.0f}s, " if rem is not None else "") + f"hard stop in {stop:.0f}s")
        return "; ".join(parts)

    @staticmethod
    def _eta_text(plan, jid: int, now: float) -> str:
        basis, blocker, prog = plan.eta_info[jid]
        upper = max(0, plan.eta_upper[jid] - now)
        if basis in ("progress", "rough", "early"):
            rough = {"rough": ", rough", "early": ", early - wide margin"}.get(basis, "")
            return (f"est. start in ~{max(0, plan.eta[jid] - now):.0f}s "
                    f"(#{blocker} is {100 * prog:.0f}% done{rough}); at most {upper:.0f}s")
        return f"est. start in up to {upper:.0f}s (wall limit; #{blocker} has not reported enough progress yet)"

    def _start(self, job: Job, pl, backfilled: bool, now: float) -> None:
        spec = job.spec
        for gi, name in pl.evict:
            self.store.audit("MODEL_EVICT", None, {"gpu": gi, "model": name, "for_job": job.id}, now)
            self.note_pinned_eviction(gi, name, f"job {job.id}", now)
            self._unload(name, f"evicted for job {job.id}", now)
        self.ledger.commit(job.id, spec, pl, now)
        if spec.model and pl.gpu is not None and not pl.warm:
            self._load_ts[self.ledger._n(spec.model)] = now
        if spec.model and pl.gpu is not None:
            self.store.audit("MODEL_WARM" if pl.warm else "MODEL_LOAD", job.id,
                             {"gpu": pl.gpu, "model": spec.model, "mb": spec.model_vram_mb,
                              **({"gpu_mb": pl.gpu_mb, "cpu_mb": pl.cpu_mb} if pl.cpu_mb else {})}, now)
        try:
            proc = runner.launch(job.id, spec, pl, spec.ram_mb, self._job_dir(job.id),
                                 self.inv.sim, self.backend, job.requeues, drain_max_s=self.cfg.drain_max_s)
        except OSError as e:
            self.ledger.release(job.id, now)
            self.store.update(job.id, state=FAILED, end_ts=now, reason=f"launch failed: {e}")
            self.store.audit("END", job.id, {"state": FAILED, "reason": f"launch failed: {e}"}, now)
            return
        first = job.first_start_ts or now
        self.store.update(job.id, state=RUNNING, start_ts=now, first_start_ts=first,
                          pid=proc.pid, note=None, reason=None,
                          alloc=json.dumps({"cores": pl.cores, "gpu": pl.gpu,
                                            "warm": pl.warm}))
        self.store.audit("START", job.id, {
            "cores": pl.cores, "gpu": pl.gpu, "model_warm": pl.warm,
            "backfilled": backfilled, "wait_s": round(now - job.submit_ts, 2),
            "attempt": job.requeues + 1}, now)
        job.start_ts = now
        self.live[job.id] = Live(job=job, proc=proc, pgid=proc.pid, start=now,
                                 last_acct=now, last_prog_ts=now, prog0=job.progress)
        job.prog0 = job.progress

    # ----------------------------------------------------------------- state
    def _write_state(self, now: float) -> None:
        pend = self.store.list([PENDING])
        st = {"ts": now, "resources": self.ledger.snapshot(),
              "running": sorted(self.live), "pending": [j.id for j in pend]}
        tmp = self.home / "state.json.tmp"
        tmp.write_text(json.dumps(st))
        os.replace(tmp, self.home / "state.json")

    def start_proxy(self, upstream: str, host: str = "127.0.0.1", port: int = 11435, sizes=None, **opts):
        """Serve the request-level proxy (see proxy.py) from this daemon, sharing its ledger."""
        from .proxy import Gate, Proxy
        gate = Gate(self.ledger, self.lock, self.adapter, store=self.store, cfg=self.cfg, daemon=self, clock=self.clock,
                    sizes=sizes, **opts)
        self.proxy = gate
        self.proxy_server = Proxy(gate, upstream, host, port).start()
        return self.proxy_server

    def active(self) -> bool:
        return bool(self.live) or bool(self.store.list([PENDING, RUNNING]))

    # ------------------------------------------------------------------ loop
    def run(self, exit_when_idle: Optional[float] = None, max_s: Optional[float] = None) -> None:
        idle_since, t0 = None, time.time()
        while not self.stop:
            self.tick()
            now = time.time()
            if exit_when_idle is not None:
                if self.active():
                    idle_since = None
                else:
                    idle_since = idle_since or now
                    if now - idle_since >= exit_when_idle:
                        break
            if max_s is not None and now - t0 > max_s:
                break
            time.sleep(self.cfg.tick_s)
        self.shutdown()

    def shutdown(self) -> None:
        """Stop the daemon; leave nothing running behind it."""
        now = self.clock()
        if getattr(self, "proxy_server", None) is not None:
            self.proxy_server.stop()
            self.proxy_server = None
        for lv in list(self.live.values()):
            runner.kill_group(lv.pgid)
            try:
                lv.proc.wait(timeout=2)
            except Exception:
                pass
            self.store.update(lv.job.id, state=PENDING, pid=None, alloc=None,
                              reason="daemon stopped", requeues=lv.job.requeues + 1)
            self.store.audit("SHUTDOWN_REQUEUE", lv.job.id, {}, now)
        self.live.clear()

