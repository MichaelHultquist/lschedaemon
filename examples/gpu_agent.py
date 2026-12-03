#!/usr/bin/env python3
"""An agent that really allocates VRAM, so the scheduler can be tested on a GPU.

Allocation backends, tried in order:
  1. PyTorch (if installed and CUDA is available)
  2. CUDA driver API via ctypes (libcuda.so.1; no extra packages needed)
  3. --fake / LSCHED_GPU_FAKE=1: allocate nothing (dry run on machines without a GPU)

It allocates `weights-mb` (stands in for model weights) and `kv-mb` (stands in
for KV cache), touches every byte so the memory is really committed, then does
`steps` units of work. Only the KV part is *reported* as the job's own VRAM,
matching the scheduler's model where weights are accounted separately.
"""
import argparse
import ctypes
import os
import sys

from lsched.client import Agent

p = argparse.ArgumentParser()
p.add_argument("--weights-mb", type=int, default=0)
p.add_argument("--kv-mb", type=int, default=0)
p.add_argument("--steps", type=int, default=10)
p.add_argument("--step-s", type=float, default=0.3)
p.add_argument("--ckpt-every", type=int, default=100)
p.add_argument("--fake", action="store_true")
args = p.parse_args()
CHUNK_MB = 128


class Torch:
    name = "torch"

    def __init__(self):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("torch has no CUDA")
        self.t, self.held = torch, []

    def alloc(self, mb):
        x = self.t.empty(mb * 1024 * 1024, dtype=self.t.uint8, device="cuda")
        x.fill_(1)
        self.t.cuda.synchronize()
        self.held.append(x)


class Driver:
    name = "cuda-driver-ctypes"

    def __init__(self):
        lib = None
        for path in ("libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1"):
            try:
                lib = ctypes.CDLL(path)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("libcuda.so.1 not found")
        self.lib = lib
        self._ok(lib.cuInit(0), "cuInit")
        dev, self.ctx = ctypes.c_int(), ctypes.c_void_p()
        self._ok(lib.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        self._ok(lib.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), dev), "cuDevicePrimaryCtxRetain")
        self._ok(lib.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
        self.ptrs = []

    @staticmethod
    def _ok(rc, what):
        if rc != 0:
            raise RuntimeError(f"{what} failed with CUDA error {rc}")

    def alloc(self, mb):
        ptr, n = ctypes.c_ulonglong(), ctypes.c_size_t(mb * 1024 * 1024)
        self._ok(self.lib.cuMemAlloc_v2(ctypes.byref(ptr), n), "cuMemAlloc")
        self._ok(self.lib.cuMemsetD8_v2(ptr, ctypes.c_ubyte(1), n), "cuMemsetD8")
        self._ok(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")
        self.ptrs.append(ptr)


class Fake:
    name = "fake"

    def alloc(self, mb):
        pass


def pick_backend():
    if args.fake or os.environ.get("LSCHED_GPU_FAKE") == "1":
        return Fake()
    errs = []
    for cls in (Torch, Driver):
        try:
            return cls()
        except Exception as e:                       # noqa: BLE001 - report all reasons
            errs.append(f"{cls.name}: {e}")
    print("no CUDA backend available:\n  " + "\n  ".join(errs), flush=True)
    sys.exit(2)


a = Agent()
tag = f"[job {a.job_id} attempt {a.requeues + 1}]"
state = a.load_checkpoint() or {}
step = state.get("step", 0)
be = pick_backend()
print(f"{tag} backend={be.name} weights={args.weights_mb}MB kv={args.kv_mb}MB resume_step={step}", flush=True)

try:
    held = 0
    for label, total in (("weights", args.weights_mb), ("kv", args.kv_mb)):
        left = total
        while left > 0:
            if a.preempt_requested:
                raise KeyboardInterrupt
            n = min(CHUNK_MB, left)
            be.alloc(n)
            left -= n
            held += n
            a.heartbeat(vram_mb=(held - args.weights_mb) if label == "kv" else 0)
except KeyboardInterrupt:
    a.save_checkpoint({"step": step})
    print(f"{tag} preempted while allocating", flush=True)
    sys.exit(a.EXIT_PREEMPTED)
except Exception as e:                               # noqa: BLE001 - typically CUDA OOM
    print(f"{tag} ALLOCATION FAILED: {e}", flush=True)
    sys.exit(3)

print(f"{tag} holding {held}MB on GPU", flush=True)
a.heartbeat(progress=step / args.steps, vram_mb=args.kv_mb)
while step < args.steps:
    if a.sleep(args.step_s):
        a.save_checkpoint({"step": step})
        print(f"{tag} preempted at step {step}; checkpoint saved", flush=True)
        sys.exit(a.EXIT_PREEMPTED)
    step += 1
    a.heartbeat(progress=step / args.steps, vram_mb=args.kv_mb)
    if step % args.ckpt_every == 0:
        a.save_checkpoint({"step": step})
print(f"{tag} done", flush=True)
