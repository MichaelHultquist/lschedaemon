"""Job specification, states and admission validation."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Optional

CLASSES = ("interactive", "service", "background")
# Class base priorities. The gaps are deliberately larger than the age boost
# and fair-share penalty, so a class always dominates within a normal queue.
CLASS_BASE = {"interactive": 1000, "service": 500, "background": 100}

PENDING = "PENDING"
RUNNING = "RUNNING"
COMPLETED = "COMPLETED"
FAILED = "FAILED"
CANCELLED = "CANCELLED"
KILLED = "KILLED"  # stopped by the enforcer (budget/limit exceeded)
TERMINAL = {COMPLETED, FAILED, CANCELLED, KILLED}


@dataclass
class JobSpec:
    name: str
    command: list
    user: str = "default"
    cls: str = "background"
    # --- resource request -------------------------------------------------
    cpus: int = 1
    ram_mb: int = 256
    vram_mb: int = 0               # per-job GPU memory (KV cache, activations)
    model: Optional[str] = None    # model that must be resident on the GPU
    model_vram_mb: int = 0         # weight size; shared between jobs using it
    allow_spill: bool = False      # model_vram_mb is the TOTAL size; part may live in RAM (slower, runs)
    # --- budgets / limits (None = unlimited) -----------------------------
    max_wall_s: float = 3600
    max_tokens: Optional[int] = None
    max_tool_calls: Optional[int] = None
    stuck_after_s: Optional[float] = None   # no progress for this long -> kill
    hb_timeout_s: Optional[float] = None    # no heartbeat for this long -> kill
    # --- scheduling -------------------------------------------------------
    preemptible: Optional[bool] = None      # default: True for background only
    grace_s: float = 5                      # time allowed to checkpoint
    max_requeues: int = 3
    priority: int = 0
    depends_on: list = field(default_factory=list)
    # --- policy hints (recorded + exported to the job; enforcement is the
    #     sandbox layer's job, see README) -----------------------------------
    egress: list = field(default_factory=list)
    cwd: Optional[str] = None

    def __post_init__(self):
        if self.preemptible is None:
            self.preemptible = self.cls == "background"

    @property
    def needs_gpu(self) -> bool:
        return self.vram_mb > 0 or self.model_vram_mb > 0

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> "JobSpec":
        d = json.loads(s)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


from .ledger import SPILL_MIN_GPU_FRAC


def validate(spec: JobSpec, inv) -> list:
    """Admission control: return a list of reasons the job can NEVER run here."""
    errs = []
    if not spec.command:
        errs.append("empty command")
    if spec.cls not in CLASSES:
        errs.append(f"unknown class {spec.cls!r} (expected one of {CLASSES})")
    if spec.cpus < 1:
        errs.append("cpus must be >= 1")
    if spec.cpus > len(inv.cores):
        errs.append(f"requests {spec.cpus} cpus, machine has {len(inv.cores)}")
    if spec.ram_mb > inv.ram_mb:
        errs.append(f"requests {spec.ram_mb} MB RAM, schedulable RAM is {inv.ram_mb} MB")
    if spec.model_vram_mb and not spec.model:
        errs.append("model_vram_mb given without a model name")
    if spec.needs_gpu:
        biggest = max((g.total_mb for g in inv.gpus), default=0)
        need = spec.vram_mb + spec.model_vram_mb
        if spec.allow_spill and not spec.model:
            errs.append("allow_spill needs a model name")
        if not inv.gpus:
            errs.append("requests GPU memory but no GPU is present")
        elif spec.allow_spill and spec.model:
            on_gpu = min(spec.model_vram_mb, max(0, biggest - spec.vram_mb))
            if on_gpu < SPILL_MIN_GPU_FRAC * spec.model_vram_mb:
                errs.append(f"with spill, at most {on_gpu} of {spec.model_vram_mb} MB fit on the largest GPU "
                            f"({biggest} MB); need at least {SPILL_MIN_GPU_FRAC:.0%}")
            else:
                hold = max(spec.model_vram_mb - on_gpu, int(round(spec.model_vram_mb * (1 - SPILL_MIN_GPU_FRAC))))
                if spec.ram_mb + hold > inv.ram_mb:
                    errs.append(f"until the real split is known, {hold} MB of RAM is held for the spilled part "
                                f"(worst case); with {spec.ram_mb} MB for the job that exceeds schedulable RAM {inv.ram_mb} MB")
        elif need > biggest:
            errs.append(f"requests {need} MB VRAM, largest GPU has {biggest} MB")
    if spec.max_wall_s <= 0:
        errs.append("max_wall_s must be positive")
    return errs
