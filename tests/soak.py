"""A soak harness: a mixed agent load through the proxy against the fake Ollama server, sampling the daemon's own
resource use. `python3 tests/soak.py 600` runs it for ten minutes and prints a table; the unit test runs 15 seconds.

It checks what a long-running daemon must not do: leak file descriptors or threads, let the audit database grow
without bound for a steady load, leave requests queued, or break the audit chain.
"""
import http.client
import json
import os
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fake_ollama  # noqa: E402
from lsched.adapters.ollama import OllamaAdapter  # noqa: E402
from lsched.daemon import Daemon  # noqa: E402
from lsched.inventory import from_sim  # noqa: E402
from lsched.policy import Config  # noqa: E402

SZ = {"big:14b": 9000, "mid:7b": 4500, "alt:8b": 7000, "tiny:1b": 1300}


def fds() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return -1


def run(duration: float, seed: int = 1, sample_every: float = 2.0, load_s: float = 0.05):
    rnd = random.Random(seed)
    saved = fake_ollama.LOAD_S
    fake_ollama.LOAD_S = load_s
    srv, url = fake_ollama.start(models=SZ, capacity_mb=16384,
                                 tok_by_model={"big:14b": .004, "mid:7b": .003, "alt:8b": .003, "tiny:1b": .001})
    home = Path(tempfile.mkdtemp())
    from_sim("cpus=4,ram=8000,vram=16384").save(home / "inventory.json")
    d = Daemon(home, Config(tick_s=0.1, model_ttl_s=3, reconcile_every_s=1.0), adapter=OllamaAdapter(url))
    d.set_conflicts([("big:14b", "alt:8b")])
    px = d.start_proxy(url, port=0, sizes=SZ, hold_s=1.0, max_wait_s=4.0, max_queue_s=30.0)
    stats = {"ok": 0, "err": 0, "503": 0}
    mu = threading.Lock()
    t_end = time.time() + duration

    def one(model, cls, n):
        try:
            c = http.client.HTTPConnection("127.0.0.1", px.port, timeout=60)
            c.request("POST", "/api/generate", json.dumps({"model": model, "prompt": "x", "stream": True,
                                                           "options": {"num_predict": n, "num_ctx": 4096}}),
                      {"X-Lsched-Class": cls})
            r = c.getresponse()
            r.read()
            with mu:
                stats["ok" if r.status == 200 else ("503" if r.status == 503 else "err")] += 1
            c.close()
        except Exception:  # noqa: BLE001
            with mu:
                stats["err"] += 1

    def agent(model, cls, n, gap):
        while time.time() < t_end:
            one(model, cls, n)
            time.sleep(gap * rnd.uniform(0.5, 1.5))

    ths = [threading.Thread(target=agent, args=a, daemon=True) for a in (
        ("big:14b", "interactive", 8, 1.5), ("tiny:1b", "service", 2, 0.5), ("alt:8b", "background", 30, 0.0),
        ("mid:7b", "background", 20, 0.0), ("mid:7b", "background", 12, 0.3))]
    for t in ths:
        t.start()
    rows, base_fd, base_th = [], None, None
    while time.time() < t_end:
        time.sleep(sample_every)
        with d.lock:
            q = len(d.proxy.waiting)
        row = {"t": round(duration - (t_end - time.time())), "fds": fds(), "threads": threading.active_count(),
               "queue": q, "audit_rows": d.store.conn.execute("SELECT COUNT(*) FROM audit").fetchone()[0], **stats}
        rows.append(row)
        if base_fd is None and row["t"] >= sample_every * 2:     # after warm-up
            base_fd, base_th = row["fds"], row["threads"]
    for t in ths:
        t.join(30)
    time.sleep(1.0)
    with d.lock:
        left = len(d.proxy.waiting) + len(d.proxy.inflight)
    ok, bad = d.store.verify_audit()
    res = {"rows": rows, "requests": dict(stats), "left_in_proxy": left, "audit_ok": ok,
           "fd_growth": (rows[-1]["fds"] - base_fd) if base_fd is not None else 0,
           "thread_growth": (rows[-1]["threads"] - base_th) if base_th is not None else 0,
           "audit_rows": rows[-1]["audit_rows"] if rows else 0, "evictions": d.proxy.counts["evictions"]}
    d.shutdown()
    srv.shutdown()
    fake_ollama.LOAD_S = saved
    return res


if __name__ == "__main__":
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    out = run(dur)
    for r in out["rows"][:: max(1, len(out["rows"]) // 15)]:
        print(r)
    print({k: v for k, v in out.items() if k != "rows"})
