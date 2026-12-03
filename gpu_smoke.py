#!/usr/bin/env python3
"""GPU smoke test: do the scheduler's VRAM numbers match what the GPU says?

    python3 gpu_smoke.py            # real GPU (run inside WSL2/Linux with nvidia-smi)
    python3 gpu_smoke.py --dry-run  # logic check only: simulated GPU, fake allocations

Checks
  T0  GPU detected by lsched and its size matches nvidia-smi
  T1  accounting accuracy: observed VRAM vs declared (weights + KV)
  T2  can nvidia-smi attribute VRAM to individual processes? (informational)
  T3  VRAM over-use is killed, and the memory is actually returned afterwards
  T4  preemption under real VRAM pressure: no OOM, no overlap, job resumes
"""
import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from lsched import inventory as inv_mod
from lsched.daemon import Daemon
from lsched.policy import Config
from lsched.spec import JobSpec

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
ARGS = ap.parse_args()
AGENT = str(ROOT / "examples" / "gpu_agent.py")
RESULTS = []


def smi(*q):
    try:
        return subprocess.run(["nvidia-smi", *q], capture_output=True, text=True, timeout=15).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def used_mb():
    if ARGS.dry_run:
        return None
    out = smi("--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0")
    return int(float(out.splitlines()[0])) if out else None


def record(name, status, detail):
    RESULTS.append((name, status, detail))
    print(f"[{status:<4}] {name}: {detail}", flush=True)


class Sampler(threading.Thread):
    """Poll nvidia-smi so we can see the peak memory a scenario really reached."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stop, self.series = 0, False, []

    def run(self):
        while not self.stop:
            u = used_mb()
            if u is not None:
                self.peak = max(self.peak, u)
                self.series.append((time.time(), u))
            time.sleep(0.2)


def main():
    tmp = tempfile.TemporaryDirectory()
    home = Path(tmp.name)
    inv = inv_mod.from_sim("cpus=4,ram=8000,vram=16384") if ARGS.dry_run else inv_mod.detect()
    inv.save(home / "inventory.json")
    d = Daemon(home, Config(tick_s=0.2, model_ttl_s=600, model_overhead_mb=150))
    st = d.store
    env_note = "DRY RUN (simulated GPU, fake allocations)" if ARGS.dry_run else "REAL GPU"
    print(f"== lsched GPU smoke test: {env_note}")

    def submit(name, **kw):
        return st.submit(JobSpec(name=name, **kw))

    def drive(cond, timeout=60.0):
        end = time.time() + timeout
        while time.time() < end:
            d.tick()
            if cond():
                return True
            time.sleep(0.15)
        return False

    def finished(*ids):
        return lambda: all(st.get(i).state in ("COMPLETED", "FAILED", "KILLED", "CANCELLED") for i in ids)

    def agent_cmd(*a):
        return [sys.executable, AGENT, *map(str, a)] + (["--fake"] if ARGS.dry_run else [])

    def log(jid):
        p = home / "jobs" / str(jid) / "stdout.log"
        return p.read_text() if p.exists() else ""

    try:
        # ---- T0 detection ---------------------------------------------------
        total = inv.gpus[0].total_mb if inv.gpus else 0
        smi_total = smi("--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0")
        if ARGS.dry_run:
            record("T0 detection", "SKIP", "dry run")
        elif inv.gpus and smi_total and int(float(smi_total.splitlines()[0])) == total:
            record("T0 detection", "PASS", f"{inv.gpus[0].name}, {total} MB, matches nvidia-smi")
        else:
            record("T0 detection", "FAIL", f"lsched sees {[g.total_mb for g in inv.gpus]}, nvidia-smi says {smi_total!r}")
            return
        baseline = used_mb()
        if baseline is not None and baseline > 600:
            print(f"  note: {baseline} MB already in use by other programs; results include that")

        # ---- T1 + T2 accounting accuracy and per-process visibility ---------
        w, kv = int(total * 0.15), int(total * 0.05)
        j = submit("acct", command=agent_cmd("--weights-mb", w, "--kv-mb", kv, "--steps", 12, "--step-s", 0.4),
                   ram_mb=1500, model="m-acct", model_vram_mb=w, vram_mb=kv, max_wall_s=60)
        drive(lambda: st.get(j).progress >= 0.25 or st.get(j).state in ("FAILED", "KILLED"), 40)
        time.sleep(0.6)
        observed = used_mb()
        apps = "" if ARGS.dry_run else smi("--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")
        gpu_used_by_ledger = d.ledger.snapshot()["gpus"][0]["used_mb"]
        drive(finished(j), 40)
        if st.get(j).state != "COMPLETED":
            record("T1 accounting", "FAIL", f"job {st.get(j).state}: {st.get(j).reason}\n{log(j)}")
        elif observed is None:
            record("T1 accounting", "SKIP", f"dry run; ledger said {gpu_used_by_ledger} MB")
        else:
            delta = observed - baseline
            over = delta - gpu_used_by_ledger
            ok = abs(over) <= max(100, 0.05 * gpu_used_by_ledger)
            record("T1 accounting", "PASS" if ok else "FAIL",
                   f"ledger (incl. 150 MB overhead) {gpu_used_by_ledger} MB; GPU really used +{delta} MB "
                   f"(ledger off by {over:+d} MB; was +119 before overhead accounting)")
        if ARGS.dry_run:
            record("T2 per-process VRAM visibility", "SKIP", "dry run")
        else:
            usable = [l for l in apps.splitlines() if l.strip() and "N/A" not in l and "[" not in l]
            record("T2 per-process VRAM visibility", "INFO",
                   "nvidia-smi can attribute VRAM to processes" if usable else
                   f"NOT available (compute-apps output: {apps!r}); VRAM limits must rely on what jobs report")

        # ---- T3 VRAM over-use is killed and memory is returned --------------
        cheat = submit("cheat", command=agent_cmd("--weights-mb", int(total * 0.05), "--kv-mb", int(total * 0.12),
                                                  "--steps", 100, "--step-s", 0.2),
                       ram_mb=1500, model="m-cheat", model_vram_mb=int(total * 0.05),
                       vram_mb=int(total * 0.03), max_wall_s=60)
        drive(finished(cheat), 40)
        job = st.get(cheat)
        killed = job.state == "KILLED" and (job.reason or "").startswith("vram")
        returned, t_ret = None, None
        if not ARGS.dry_run:
            t1 = time.time()
            while time.time() - t1 < 10:
                u = used_mb()
                if u is not None and u <= baseline + 200:
                    returned, t_ret = True, time.time() - t1
                    break
                time.sleep(0.3)
            else:
                returned = False
        if not killed:
            record("T3 over-use enforcement", "FAIL", f"state={job.state} reason={job.reason}\n{log(cheat)}")
        elif returned is False:
            record("T3 over-use enforcement", "FAIL", "job killed but VRAM was NOT returned within 10 s (leak)")
        else:
            extra = "" if returned is None else f"; VRAM returned {t_ret:.1f}s after kill"
            record("T3 over-use enforcement", "PASS", f"killed: {job.reason}{extra}")

        # ---- T4 preemption under real VRAM pressure -------------------------
        smp = Sampler()
        smp.start()
        bgw, bgk = int(total * 0.55), int(total * 0.12)       # 67% of the GPU
        iaw, iak = int(total * 0.25), int(total * 0.12)       # 37% -> together > 100%
        bg = submit("bg-big", command=agent_cmd("--weights-mb", bgw, "--kv-mb", bgk, "--steps", 30, "--step-s", 0.3),
                    ram_mb=1500, cls="background", model="m-big", model_vram_mb=bgw, vram_mb=bgk, grace_s=8)
        drive(lambda: st.get(bg).progress >= 0.2, 60)
        ia = submit("ia-chat", command=agent_cmd("--weights-mb", iaw, "--kv-mb", iak, "--steps", 6, "--step-s", 0.3),
                    ram_mb=1500, cls="interactive", model="m-chat", model_vram_mb=iaw, vram_mb=iak)
        done = drive(finished(ia, bg), 120)
        smp.stop = True
        time.sleep(0.3)
        rows = {(r["event"], r["job_id"], json.loads(r["detail"]).get("attempt")): r["ts"] for r in st.audit_rows()}
        bgj, iaj = st.get(bg), st.get(ia)
        problems = []
        if not done:
            problems.append("timed out")
        if iaj.state != "COMPLETED":
            problems.append(f"interactive {iaj.state} ({iaj.reason})")
        if bgj.state != "COMPLETED" or bgj.requeues != 1:
            problems.append(f"bg {bgj.state}, requeues={bgj.requeues}")
        if "ALLOCATION FAILED" in log(ia) + log(bg):
            problems.append("a job hit CUDA out-of-memory")
        if ("REQUEUE", bg, None) not in rows and not any(k[0] == "REQUEUE" and k[1] == bg for k in rows):
            problems.append("bg was never preempted")
        if not ARGS.dry_run and smp.peak > total:
            problems.append(f"peak {smp.peak} MB exceeded GPU size")
        if problems:
            record("T4 preemption under VRAM pressure", "FAIL", "; ".join(problems) + f"\n--bg--\n{log(bg)}\n--ia--\n{log(ia)}")
        else:
            peak = "n/a" if ARGS.dry_run else f"{smp.peak} MB of {total} MB"
            record("T4 preemption under VRAM pressure", "PASS",
                   f"bg preempted, interactive ran, bg resumed (requeues={bgj.requeues}); GPU peak {peak}")
        ok, bad = st.verify_audit()
        record("audit chain", "PASS" if ok else "FAIL", "intact" if ok else f"broken at {bad}")
    finally:
        d.shutdown()
        tmp.cleanup()

    print("\n== summary")
    for n, s, _ in RESULTS:
        print(f"  {s:<5} {n}")
    sys.exit(1 if any(s == "FAIL" for _, s, _ in RESULTS) else 0)


main()
