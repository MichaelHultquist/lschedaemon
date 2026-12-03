"""Process launch, per-job measurement and enforcement primitives.

Backends
  process  (default) core pinning via sched_setaffinity + RSS polling from /proc.
           Works anywhere on Linux without privileges. Limits are enforced
           *reactively*: a job can overshoot for up to one tick before the kill.
  systemd  wraps the command in `systemd-run --user --scope` so the kernel
           enforces MemoryMax / AllowedCPUs (cgroups v2) - a hard limit. Needs
           a working systemd user session; not exercised by the test-suite.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path
from typing import Optional

PAGE_MB = os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
CLK_TCK = os.sysconf("SC_CLK_TCK")
PKG_ROOT = str(Path(__file__).resolve().parent.parent)


def launch(job_id: int, spec, placement, ram_mb: int, job_dir: Path, sim: bool,
           backend: str = "process", requeues: int = 0, drain_max_s: float = 0.0) -> subprocess.Popen:
    job_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "LSCHED_JOB_ID": str(job_id),
        "LSCHED_DIR": str(job_dir),
        "LSCHED_CHECKPOINT": str(job_dir / "checkpoint.json"),
        "LSCHED_MODEL_WARM": "1" if placement.warm else "0",
        "LSCHED_VRAM_MB": str(spec.vram_mb),
        "LSCHED_RAM_MB": str(ram_mb),
        "LSCHED_REQUEUES": str(requeues),
        "LSCHED_GRACE_S": str(spec.grace_s),
        "LSCHED_DRAIN_MAX_S": str(drain_max_s),
        "LSCHED_EGRESS": ",".join(spec.egress),
        "LSCHED_GPU": "" if placement.gpu is None else str(placement.gpu),
        "PYTHONPATH": PKG_ROOT + os.pathsep + env.get("PYTHONPATH", ""),
    })
    if placement.gpu is not None and not sim:
        env["CUDA_VISIBLE_DEVICES"] = str(placement.gpu)
    cmd = list(spec.command)
    if backend == "systemd":
        cmd = ["systemd-run", "--user", "--scope", "--quiet",
               "-p", f"MemoryMax={ram_mb}M",
               "-p", "MemorySwapMax=0",          # a limit that swaps instead of killing is not a limit
               "-p", f"AllowedCPUs={','.join(map(str, placement.cores))}", "--"] + cmd
    log = open(job_dir / "stdout.log", "ab")
    try:
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
            cwd=spec.cwd or str(job_dir), start_new_session=True)
    finally:
        log.close()
    # Pin right after spawn (avoids preexec_fn, which is unsafe in threaded
    # parents). Children forked later inherit the mask; the race window is the
    # interpreter start-up time.
    # Also for the systemd backend: AllowedCPUs only takes effect if the user manager has the cpuset controller
    # delegated (not the default; found on a real WSL2 host), and the scope's process is this pid, so the mask is inherited.
    if backend in ("process", "systemd") and not sim:
        try:
            os.sched_setaffinity(proc.pid, set(placement.cores))
        except OSError:
            pass
    return proc


def proc_stats(pgid: int) -> tuple:
    """(rss_mb, cpu_seconds) summed over every live process in the group."""
    rss, ticks = 0.0, 0
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                s = f.read()
            fields = s[s.rindex(")") + 2:].split()
            if int(fields[2]) != pgid:
                continue
            ticks += int(fields[11]) + int(fields[12])
            with open(f"/proc/{name}/statm") as f:
                rss += int(f.read().split()[1]) * PAGE_MB
        except (OSError, ValueError, IndexError):
            continue
    return rss, ticks / CLK_TCK


def read_heartbeat(job_dir: Path) -> Optional[dict]:
    try:
        return json.loads((job_dir / "hb.json").read_text())
    except (OSError, ValueError):
        return None


def signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def kill_group(pgid: int) -> None:
    signal_group(pgid, signal.SIGKILL)
