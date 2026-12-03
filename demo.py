#!/usr/bin/env python3
"""End-to-end demo on a simulated 6-core / 6 GB / 12 GB-VRAM machine.

Everything goes through the real CLI and a real daemon process; only the
hardware numbers are simulated and the "agents" are examples/sim_agent.py.

    python3 demo.py
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGENT = str(ROOT / "examples" / "sim_agent.py")
PY = sys.executable
home = tempfile.mkdtemp(prefix="lsched-demo-")
env = {**os.environ, "LSCHED_HOME": home, "PYTHONPATH": str(ROOT)}


def lsched(*args, capture=False):
    r = subprocess.run([PY, "-m", "lsched", *args], env=env, cwd=ROOT,
                       capture_output=capture, text=True)
    return r.stdout.rstrip() if capture else r.returncode


def submit(name, user, cls, agent_args, **opts):
    cmd = ["submit", "--name", name, "--user", user, "--class", cls]
    for k, v in opts.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    out = lsched(*cmd, "--", PY, AGENT, *map(str, agent_args), capture=True)
    return int(out)


def banner(t):
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


banner("1. Simulated machine")
lsched("init", "--sim", "cpus=6,ram=6000,vram=12000")

banner("2. Initial submissions (daemon not started yet)")
LLAMA = dict(model="llama-8b", model_vram=5000, vram=1000)
QWEN = dict(model="qwen-14b", model_vram=9000, vram=1000)
a = submit("research-A", "alice", "background", ["--steps", 16, "--step-s", 0.5], ram=300, wall=60, **LLAMA)
b = submit("summarize-B", "bob", "background", ["--steps", 16, "--step-s", 0.5], ram=300, wall=60, **LLAMA)
c = submit("analysis-C", "alice", "background", ["--steps", 6, "--step-s", 0.5], ram=300, wall=60, **QWEN)
d = submit("indexer-D", "bob", "background", ["--steps", 8, "--step-s", 0.5], ram=200, wall=20)
e = submit("crawler-E", "alice", "background", ["--steps", 4, "--step-s", 0.5], ram=200, wall=120)
f = submit("stuck-F", "bob", "background", ["--steps", 50, "--step-s", 0.3, "--stall-after", 2], ram=200, wall=60, stuck=3)
g = submit("memhog-G", "alice", "background", ["--steps", 50, "--alloc-mb", 400], ram=100, wall=60)
h = submit("chatty-H", "bob", "background", ["--steps", 100, "--step-s", 0.2, "--tokens-per-step", 25], ram=200, wall=60, max_tokens=150)
print(f"submitted jobs {a}..{h}")

bad = subprocess.run([PY, "-m", "lsched", "submit", "--name", "too-big", "--cpus", "64", "--", "true"],
                     env=env, cwd=ROOT, capture_output=True, text=True)
print("admission control on an impossible job ->", bad.stderr.strip().replace("\n", " | "))

banner("3. Start the daemon")
daemon = subprocess.Popen([PY, "-m", "lsched", "run", "--exit-when-idle", "2"], env=env, cwd=ROOT)
t0 = time.time()


def at(t):
    time.sleep(max(0, t0 + t - time.time()))


def snap(label):
    print(f"\n--- t={time.time() - t0:4.1f}s  {label} ---")
    print(lsched("top", capture=True))


at(3.0)
snap("A & B share one copy of llama-8b weights (7000 MB, not 12000); C is waiting; "
     "D backfilled; E blocked by the backfill window; F/G/H being policed")

at(5.5)
banner("4. An INTERACTIVE job arrives that needs the big model")
i = submit("chat-I", "carol", "interactive", ["--steps", 6, "--step-s", 0.5], ram=300, wall=60, **QWEN)
print(f"submitted interactive job #{i}")
at(7.5)
snap("A and B were asked to checkpoint; I took the GPU; C now shares qwen-14b with I")

proc_exit = daemon.wait(timeout=120)

banner("5. Final state")
print(lsched("queue", capture=True))

banner("6. Audit timeline (hash-chained)")
print(lsched("audit", capture=True))

banner("7. Fair-share usage and right-sizing")
print(lsched("usage", capture=True))

banner("8. Audit integrity")
print(lsched("verify", capture=True))
print(f"\nstate directory kept at {home}")
