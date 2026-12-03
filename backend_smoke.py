#!/usr/bin/env python3
"""Does the systemd/cgroup backend really enforce what the ledger promises? (run inside WSL2/Linux with systemd)

    python3 backend_smoke.py                 # real: --backend systemd
    python3 backend_smoke.py --backend process   # same checks with the default backend (what the cgroup adds shows up as the difference)
    python3 backend_smoke.py --dry-run       # logic check; implies --backend process

WSL2 needs systemd enabled:  /etc/wsl.conf  ->  [boot]\nsystemd=true   (then `wsl --shutdown` from Windows).
No GPU and no Ollama are used; the jobs are examples/sim_agent.py.

  B0  preconditions: user systemd running, `systemd-run --user --scope` works, memory + cpuset controllers delegated
  B1  CPU pinning: the job sees exactly the cores the ledger gave it (Cpus_allowed_list)
  B2  RAM limit: a job that touches 3x its declared RAM is stopped; who stopped it (cgroup OOM or lsched's monitor)
  B3  signals: SIGUSR1 (preempt notice) reaches the agent through the scope; preempted job checkpoints, exits 75, resumes
  B4  cancel: the whole process tree dies, nothing is left behind in the scope
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from lsched import inventory as inv_mod
from lsched.daemon import Daemon
from lsched.policy import Config
from lsched.spec import JobSpec

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["systemd", "process"], default=None)
ap.add_argument("--dry-run", action="store_true")
ARGS = ap.parse_args()
BACKEND = "process" if ARGS.dry_run else (ARGS.backend or "systemd")
AGENT = str(ROOT / "examples" / "sim_agent.py")
RESULTS = []
NCPU = os.cpu_count() or 2


def record(name, status, detail):
    RESULTS.append((name, status))
    print(f"[{status}] {name}: {detail}", flush=True)


PROBE = r"""
import os, re
cg = open('/proc/self/cgroup').read().strip().split('::')[-1]
base = '/sys/fs/cgroup' + cg
def rd(n):
    try: return open(base + '/' + n).read().strip()
    except OSError as e: return 'n/a'
print('PROBE cgroup=%s memory.max=%s memory.swap.max=%s cpuset.cpus.effective=%s allowed=%s' % (
    cg, rd('memory.max'), rd('memory.swap.max'), rd('cpuset.cpus.effective'),
    re.search(r'Cpus_allowed_list:\s*(\S+)', open('/proc/self/status').read()).group(1)), flush=True)
"""


def probe_line(text):
    for l in text.splitlines():
        if l.startswith("PROBE"):
            return l[6:]
    return "no PROBE line"


def sh(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, str(e)


class Rig:
    def __init__(self, cpus, real=True):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        # real inventory by default: pinning is skipped for simulated ones; B3 needs a 1-CPU box to force preemption
        (inv_mod.detect() if real else inv_mod.from_sim(f"cpus={cpus},ram=4000,vram=0")).save(self.home / "inventory.json")
        self.d = Daemon(self.home, Config(tick_s=0.2, model_ttl_s=60), backend=BACKEND)
        self.st = self.d.store

    def submit(self, name, args, **kw):
        return self.st.submit(JobSpec(name=name, command=[sys.executable, AGENT, *map(str, args)], **kw))

    def drive(self, cond, timeout=60.0):
        end = time.time() + timeout
        while time.time() < end:
            self.d.tick()
            if cond():
                return True
            time.sleep(0.15)
        return False

    def done(self, *ids):
        return lambda: all(self.st.get(i).state in ("COMPLETED", "FAILED", "KILLED", "CANCELLED") for i in ids)

    def log(self, jid):
        p = self.home / "jobs" / str(jid) / "stdout.log"
        return p.read_text() if p.exists() else ""

    def audit(self, event, jid=None):
        return [r for r in self.st.audit_rows() if r["event"] == event and (jid is None or r["job_id"] == jid)]

    def close(self):
        self.d.shutdown()
        self.tmp.cleanup()


def main():
    print(f"== lsched backend test (backend={BACKEND}{', DRY RUN' if ARGS.dry_run else ''}); {NCPU} CPUs")
    # ---- B0 ---------------------------------------------------------------------------------
    if BACKEND == "systemd":
        rc, out = sh(["systemctl", "--user", "is-system-running"])
        state = out.splitlines()[0] if out else "?"
        rc2, out2 = sh(["systemd-run", "--user", "--scope", "--quiet", "--", "true"])
        rc3, out3 = sh(["systemd-run", "--user", "--scope", "--quiet", "--", "cat", "/proc/self/cgroup"])
        ctl_rc, ctl = sh(["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=200M", "-p", "AllowedCPUs=0", "--", "true"])
        if rc2 != 0 or ctl_rc != 0:
            record("B0 preconditions", "FAIL",
                   f"user systemd is '{state}'; `systemd-run --user --scope` failed: {(out2 or ctl)[:300]}. "
                   "Enable systemd in WSL (/etc/wsl.conf: [boot] systemd=true, then `wsl --shutdown`), or check that "
                   "the memory and cpuset controllers are delegated to your user (cgroup v2).")
            return
        record("B0 preconditions", "PASS" if state in ("running", "degraded") else "WARN",
               f"user systemd '{state}'; scope with MemoryMax+AllowedCPUs accepted; job cgroup: {out3.splitlines()[-1] if out3 else '?'}")
    else:
        record("B0 preconditions", "INFO", "process backend: no cgroups involved (affinity pinning and lsched's own monitor only)")

    cpus = min(4, NCPU)
    # ---- B1 cpu pinning ---------------------------------------------------------------------
    r = Rig(cpus)
    try:
        j = r.st.submit(JobSpec(name="pin", command=[sys.executable, "-c", PROBE + "import time; time.sleep(1)"],
                                cpus=2, ram_mb=300, cls="background", max_wall_s=60))
        r.drive(r.done(j), 30)
        pl = probe_line(r.log(j))
        a = r.st.get(j)
        got = pl.split("allowed=")[-1].strip() if "allowed=" in pl else None
        n = None
        if got:
            n = sum(int(x.split("-")[-1]) - int(x.split("-")[0]) + 1 for x in got.split(","))
        eff = pl.split("cpuset.cpus.effective=")[-1].split()[0] if "cpuset.cpus.effective=" in pl else "n/a"
        ok = n == 2 and a.state == "COMPLETED"
        record("B1 cpu pinning", "PASS" if ok else "FAIL",
               f"job asked for 2 CPUs; in-job: {pl}; state {a.state}. "
               + ("" if eff != "n/a" and eff.count(",") + eff.count("-") == 0 or ok else
                  "If the cgroup's cpuset.cpus.effective lists every CPU, the cpuset controller is not delegated to your "
                  "user manager (AllowedCPUs is then silently ignored); lsched also pins with sched_setaffinity as a fallback."))
    finally:
        r.close()

    # ---- B2 RAM limit -----------------------------------------------------------------------
    r = Rig(cpus)
    try:
        hog = PROBE + ("import time\nb=[]\nfor i in range(18):\n    b.append(bytearray(50*1024*1024))\n"
                       "    for k in range(0, len(b[-1]), 4096): b[-1][k]=1\n    print('ALLOC', (i+1)*50, flush=True)\n    time.sleep(0.2)\n"
                       "print('SURVIVED', flush=True)\n")
        j = r.st.submit(JobSpec(name="hog", command=[sys.executable, "-c", hog], cpus=1, ram_mb=300, cls="background",
                                max_wall_s=60, max_requeues=0))
        r.drive(r.done(j), 60)
        a = r.st.get(j)
        lsched_kill = r.audit("KILL", j)
        lg = r.log(j)
        allocs = [int(l.split()[1]) for l in lg.splitlines() if l.startswith("ALLOC")]
        who = ("lsched's monitor (" + lsched_kill[0]["detail"] + ")") if lsched_kill else "NOT lsched (kernel/cgroup OOM kill or crash)"
        survived = "SURVIVED" in lg
        pl = probe_line(lg)
        if survived or a.state == "COMPLETED":
            record("B2 RAM limit", "FAIL", f"job declared 300 MB, touched 900 MB and finished {a.state}; in-job: {pl}. "
                   "memory.max should read 314572800 and memory.swap.max 0; anything else means the limit was not applied "
                   "(controller not delegated) or swap absorbed it.")
        else:
            record("B2 RAM limit", "PASS",
                   f"job declared 300 MB, touched up to {max(allocs or [0])} MB, ended {a.state} ({a.reason}); stopped by {who}; "
                   f"in-job: {pl}. "
                   + ("The kernel enforced the limit between lsched's monitor ticks." if BACKEND == "systemd" and not lsched_kill else
                      "lsched's polling monitor caught it; between ticks the job could have used more."))
    finally:
        r.close()

    # ---- B3 preemption signal through the scope ---------------------------------------------
    r = Rig(1, real=False)
    try:
        bg = r.submit("bg", ["--steps", 40, "--step-s", 0.25, "--load-s", 0], cpus=1, cls="background",
                      ram_mb=300, grace_s=15, max_wall_s=120)
        r.drive(lambda: r.st.get(bg).progress >= 0.2 or r.st.get(bg).state != "RUNNING", 60)
        ia = r.submit("ia", ["--steps", 3, "--step-s", 0.2, "--load-s", 0], cpus=1, cls="interactive", ram_mb=300, max_wall_s=60)
        r.drive(r.done(ia, bg), 120)
        b, i = r.st.get(bg), r.st.get(ia)
        pre = r.audit("PREEMPT", bg)
        problems = []
        if i.state != "COMPLETED":
            problems.append(f"interactive {i.state} ({i.reason})")
        if b.state != "COMPLETED" or b.requeues < 1:
            problems.append(f"bg {b.state}, requeues={b.requeues} ({b.reason})")
        if not pre:
            problems.append("no PREEMPT audited")
        if "CHECKPOINT" not in r.log(bg).upper() and "ckpt" not in r.log(bg).lower() and b.requeues >= 1:
            problems.append("no checkpoint line in the bg log (SIGUSR1 may not have reached the agent)")
        record("B3 preempt through the backend", "FAIL" if problems else "PASS",
               "; ".join(problems) if problems else f"bg preempted x{b.requeues}, checkpointed, exited and resumed; interactive completed")
    finally:
        r.close()

    # ---- B4 cancel leaves nothing behind ----------------------------------------------------
    r = Rig(cpus)
    try:
        j = r.st.submit(JobSpec(name="tree", command=["bash", "-c", "sleep 300 & sleep 300 & wait"], cpus=1, ram_mb=300,
                                cls="background", max_wall_s=120))
        r.drive(lambda: r.st.get(j).state == "RUNNING", 30)
        time.sleep(1.0)
        pid = r.st.get(j).pid
        def group():
            _, o = sh(["ps", "-o", "pid=,stat=,cmd=", "-g", str(pid)])
            return [l for l in o.splitlines() if l.strip() and not l.split()[1].startswith("Z")]

        before = len(group())
        r.st.request_cancel(j)
        r.drive(r.done(j), 30)
        time.sleep(1.0)
        left = group()
        after = len(left)
        record("B4 cancel kills the tree", "PASS" if before >= 3 and after == 0 and r.st.get(j).state == "CANCELLED" else "FAIL",
               f"processes in the job's group: {before} while running, {after} after cancel; state {r.st.get(j).state}"
               + (f"; left: {left}" if left else ""))
    finally:
        r.close()


try:
    main()
finally:
    print("\n== summary")
    for n, s in RESULTS:
        print(f"  {s:<5} {n}")
    sys.exit(1 if any(s == "FAIL" for _, s in RESULTS) else 0)
