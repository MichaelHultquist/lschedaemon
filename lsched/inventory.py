"""Hardware inventory: detect real hardware or describe a simulated machine."""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class GPU:
    index: int
    name: str
    total_mb: int


@dataclass
class Inventory:
    cores: list
    ram_mb: int                     # schedulable RAM (after OS reserve)
    gpus: list = field(default_factory=list)
    sim: bool = False               # simulated: don't pin cores, don't query NVML

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, s: str) -> "Inventory":
        d = json.loads(s)
        d["gpus"] = [GPU(**g) for g in d.get("gpus", [])]
        return cls(**d)

    def save(self, path: Path) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def load(cls, path: Path) -> "Inventory":
        return cls.from_json(Path(path).read_text())


def _meminfo_total_mb() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    raise RuntimeError("cannot read MemTotal")


def detect_gpus() -> list:
    """Query NVIDIA GPUs through nvidia-smi (a thin stand-in for NVML)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        idx, name, mem = [p.strip() for p in line.split(",")]
        gpus.append(GPU(int(idx), name, int(float(mem))))
    return gpus


def gpu_used_mb(index: int = 0):
    """Memory in use on one GPU (nvidia-smi), or None when it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(index)],
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        return int(float(out.splitlines()[0]))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def detect() -> Inventory:
    total = _meminfo_total_mb()
    reserve = max(1024, total // 10)          # keep headroom for the OS
    return Inventory(
        cores=sorted(os.sched_getaffinity(0)),
        ram_mb=max(256, total - reserve),
        gpus=detect_gpus(),
        sim=False,
    )


def from_sim(spec: str) -> Inventory:
    """Parse e.g. 'cpus=6,ram=6000,vram=12000' (vram may be 'a+b' for 2 GPUs)."""
    kv = dict(p.split("=", 1) for p in spec.split(",") if p)
    cpus = int(kv.get("cpus", 4))
    ram = int(kv.get("ram", 8192))
    gpus = []
    for i, mb in enumerate(str(kv.get("vram", "0")).split("+")):
        if int(mb) > 0:
            gpus.append(GPU(i, "sim-gpu", int(mb)))
    return Inventory(cores=list(range(cpus)), ram_mb=ram, gpus=gpus, sim=True)
