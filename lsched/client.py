"""Worker-side helper: the contract between an agent and the scheduler.

An agent that wants progress tracking, budgets and graceful preemption does:

    from lsched.client import Agent
    a = Agent()
    state = a.load_checkpoint() or {"step": 0}
    while not done:
        if a.preempt_requested:            # scheduler wants the resources back
            a.save_checkpoint(state); sys.exit(a.EXIT_PREEMPTED)
        ... do work ...
        a.add_tokens(n); a.heartbeat(progress=0.4)

Everything is plain files + one signal, so any language can implement it:
  * heartbeats  -> atomic write of $LSCHED_DIR/hb.json
  * checkpoint  -> $LSCHED_CHECKPOINT (opaque JSON, survives requeues)
  * preemption  -> SIGUSR1, then SIGKILL after the job's grace_s

Yielding. On SIGUSR1 an agent may stop at once (abort the work in flight, checkpoint, exit 75) or *drain*: finish
the current unit of work (e.g. one short model request), checkpoint after it, then exit 75. Draining loses no
work. An agent that drains reports `yield_in_s` in its heartbeats, its estimate of the seconds until its next
safe stopping point; the scheduler then allows that long (plus a margin, capped by the daemon's drain_max_s)
instead of the fixed grace_s. Agents that do not report it get grace_s exactly as before.
"""
from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Optional

EXIT_PREEMPTED = 75  # EX_TEMPFAIL: "I stopped cleanly, please run me again"


class Agent:
    EXIT_PREEMPTED = EXIT_PREEMPTED

    def __init__(self):
        self.job_id = int(os.environ.get("LSCHED_JOB_ID", "0"))
        self.dir = Path(os.environ.get("LSCHED_DIR", "."))
        self.ckpt_path = Path(os.environ.get("LSCHED_CHECKPOINT", self.dir / "checkpoint.json"))
        self.model_warm = os.environ.get("LSCHED_MODEL_WARM", "1") == "1"
        self.requeues = int(os.environ.get("LSCHED_REQUEUES", "0"))
        self.egress = [e for e in os.environ.get("LSCHED_EGRESS", "").split(",") if e]
        self.grace_s = float(os.environ.get("LSCHED_GRACE_S", "0") or 0)          # time allowed after SIGUSR1
        self.drain_max_s = float(os.environ.get("LSCHED_DRAIN_MAX_S", "0") or 0)  # most the scheduler will extend it to
        self.preempt_ts: Optional[float] = None
        self.tokens = 0
        self.tool_calls = 0
        self.progress = 0.0
        self.vram_mb = 0.0
        self._preempt = False
        signal.signal(signal.SIGUSR1, self._on_signal)

    def _on_signal(self, *_):
        if not self._preempt:
            self.preempt_ts = time.time()
        self._preempt = True

    @property
    def preempt_requested(self) -> bool:
        return self._preempt

    def add_tokens(self, n: int) -> None:
        self.tokens += n

    def add_tool_calls(self, n: int = 1) -> None:
        self.tool_calls += n

    def heartbeat(self, progress: Optional[float] = None,
                  vram_mb: Optional[float] = None, note: str = "",
                  yield_in_s: Optional[float] = None) -> None:
        """`yield_in_s`: estimated seconds until the next safe stopping point (None = unknown). It is not sticky:
        every heartbeat states it afresh, so a stale value is never reported."""
        if progress is not None:
            self.progress = progress
        if vram_mb is not None:
            self.vram_mb = vram_mb
        data = {"ts": time.time(), "progress": self.progress, "tokens": self.tokens,
                "tool_calls": self.tool_calls, "vram_mb": self.vram_mb, "note": note,
                "yield_in_s": None if yield_in_s is None else round(max(0.0, float(yield_in_s)), 3)}
        tmp = self.dir / "hb.json.tmp"
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self.dir / "hb.json")

    def save_checkpoint(self, state: dict) -> None:
        tmp = self.ckpt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, self.ckpt_path)

    def load_checkpoint(self) -> Optional[dict]:
        try:
            return json.loads(self.ckpt_path.read_text())
        except (OSError, ValueError):
            return None

    def sleep(self, seconds: float) -> bool:
        """Sleep, but wake early if preemption is requested. True if preempted."""
        end = time.time() + seconds
        while time.time() < end and not self._preempt:
            time.sleep(min(0.05, max(0.0, end - time.time())))
        return self._preempt
