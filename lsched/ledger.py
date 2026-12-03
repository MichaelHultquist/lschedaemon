"""Resource ledger: who holds which cores / RAM / VRAM, and which models are
resident on which GPU.

The ledger is the heart of admission control. On consumer hardware VRAM is not
virtualised, so the scheduler cannot rely on the hardware to stop a job taking
more than its share; instead it keeps an explicit ledger, only starts a job when
its declared request fits, and the enforcer (daemon.py) kills violators.

Model weights are accounted separately from per-job VRAM. Weights are shared:
a second job using an already-resident model only pays for its own KV cache.
Models with no running users stay resident (warm) until evicted to make room
or until their TTL expires.

Each resident model also carries a fixed `model_overhead_mb` (its CUDA context
and runtime buffers). Measured on a Quadro RTX 5000 under WSL2: +134, +139 and
+119 MB beyond the weights, so ~150 MB is a sensible default on real hardware.

`reconcile()` corrects the ledger from what a model server (e.g. Ollama's
/api/ps) says is really loaded: drops models that vanished, adopts models
loaded behind the scheduler's back (evictable, never TTL-expired), fixes
mis-declared sizes, and flags over-commit.
"""
from __future__ import annotations

import copy
import types
from dataclasses import dataclass, field
from typing import Optional

SPILL_MIN_GPU_FRAC = 0.5   # a spill-allowed model must keep at least this share of its weights on the GPU


@dataclass
class Placement:
    cores: list
    gpu: Optional[int]
    evict: list = field(default_factory=list)   # [(gpu_index, model_name)]
    warm: bool = True                           # model already resident?
    gpu_mb: Optional[int] = None                # cold spill-allowed model: weights placed on the GPU
    cpu_mb: int = 0                             # ... and the rest, held in system RAM


@dataclass
class Alloc:
    job_id: int
    cores: list
    ram_mb: int
    gpu: Optional[int]
    vram_mb: int
    model: Optional[str]
    start: float
    deadline: float
    preempting: bool = False


class Ledger:
    def __init__(self, inv, model_overhead_mb: float = 0.0, spill_min_gpu_frac: float = SPILL_MIN_GPU_FRAC,
                 vram_reserve_mb: float = 0.0):
        """`vram_reserve_mb`: VRAM per GPU that is never planned on. A model server may refuse to keep models
        resident together even when their sizes add up to less than the card (measured: Ollama on a 16 GB card
        evicted a 6.8 GB model to load an 8.6 GB one with ~700 MB to spare), so the card's nominal size is
        optimistic by that much. Planning against total - reserve makes the ledger agree with the server."""
        self.model_overhead = int(model_overhead_mb)
        self.vram_reserve = max(0, int(vram_reserve_mb))
        self.spill_min = spill_min_gpu_frac
        self.free_cores = set(inv.cores)
        self.all_cores = list(inv.cores)
        self.ram_total = inv.ram_mb
        self.ram_used = 0
        self.gpu_total = {g.index: max(0, g.total_mb - self.vram_reserve) for g in inv.gpus}   # planning cap
        self.gpu_extra = {g.index: 0 for g in inv.gpus}
        self.external = {g.index: 0 for g in inv.gpus}   # VRAM used by programs outside the model server (opt-in watch)
        self.models = {g.index: {} for g in inv.gpus}   # idx -> name -> dict
        self.allocs: dict = {}
        # Pairs of models the server does not keep resident together although their sizes fit (measured by
        # `lschedaemon calibrate`, or learned at run time). A cold model is never placed next to a conflicting one: an
        # idle conflicting model is evicted first, a busy one makes the GPU unavailable. This is finer than a
        # global VRAM reserve, which taxes every job to protect against one bad pair.
        self.conflicts: set = set()
        # Directed form of the same idea: (resident, newcomer) means "the server drops `resident` when `newcomer` is
        # loaded next to it", while the other order is fine (measured: a 14B loaded first keeps a 7B, but an idle
        # 7B is evicted when the 14B is loaded after it). A symmetric pair blocks both orders; a directed one only
        # blocks the harmful order, so the 7B may start beside a 14B that is already loaded.
        self.directed: set = set()
        # Models the operator wants kept loaded (startup preload): exempt from the idle TTL and the last to be evicted
        # to make room, but never reserved against a job that needs the space.
        self.pinned: set = set()

    # -- queries -----------------------------------------------------------
    def clone(self) -> "Ledger":
        return copy.deepcopy(self)

    def gpu_used(self, gi: int) -> int:
        return self.external[gi] + self.gpu_extra[gi] + sum(m["mb"] + self.model_overhead
                                                            for m in self.models[gi].values())

    def gpu_free(self, gi: int) -> int:
        return self.gpu_total[gi] - self.gpu_used(gi)

    @staticmethod
    def _n(name: str) -> str:
        return name if ":" in name else name + ":latest"      # Ollama's implicit tag

    def add_conflict(self, a: str, b: str, newcomer: Optional[str] = None) -> bool:
        """Record that `a` and `b` must not be resident together. Returns True if it is new.

        With `newcomer` (one of the two) only that order is recorded: loading `newcomer` while the other is
        resident breaks the pair. Without it the pair is blocked in both orders."""
        na, nb = self._n(a), self._n(b)
        if na == nb:
            return False
        if newcomer is None:
            key = frozenset((na, nb))
            if key in self.conflicts:
                return False
            self.conflicts.add(key)
            self.directed -= {(na, nb), (nb, na)}           # the symmetric rule covers both
            return True
        nn = self._n(newcomer)
        if nn not in (na, nb):
            return False
        key = (nb if nn == na else na, nn)
        if frozenset(key) in self.conflicts or key in self.directed:
            return False
        self.directed.add(key)
        return True

    def pin(self, model: str) -> None:
        self.pinned.add(self._n(model))

    def is_pinned(self, name: str) -> bool:
        return self._n(name) in self.pinned

    def reserve_idle(self, model: str, mb: int, now: float, loading_for: float = 0.0):
        """Record `model` as an idle, pinned resident (startup preload). Never evicts anything: if it does not fit
        beside what is loaded, or would break a conflicting pair, it is refused. `loading_for` seconds protect the
        entry from reconcile() while the server is still loading it (an unused entry the server does not list yet
        would otherwise be dropped as gone). Returns (ok, reason)."""
        if not self.gpu_total:
            return False, "no GPU"
        name = self.canon(model)
        if any(name in ms for ms in self.models.values()):
            self.pin(model)
            return True, "already resident"
        ns = types.SimpleNamespace(cpus=0, ram_mb=0, vram_mb=0, needs_gpu=True, model=model, model_vram_mb=int(mb),
                                   allow_spill=False, max_wall_s=0)
        pl = self.plan(ns)
        if pl is None:
            return False, "does not fit beside the resident models"
        if pl.evict:
            return False, "would have to evict " + ", ".join(n for _, n in pl.evict)
        self.commit(-1, ns, pl, now)
        self.release(-1, now)
        self.models[pl.gpu][model]["loading_until"] = now + loading_for
        self.pin(model)
        return True, ""

    def loaded(self, model: str) -> None:
        """The server finished loading a preloaded model: reconcile may trust its absence from now on."""
        n = self._n(model)
        for ms in self.models.values():
            for k, m in ms.items():
                if self._n(k) == n:
                    m.pop("loading_until", None)

    def drop_idle(self, model: str) -> None:
        n = self._n(model)
        for gi, ms in self.models.items():
            for k in [k for k in ms if self._n(k) == n and ms[k]["refs"] == 0]:
                self._drop(gi, k)

    def canon(self, model: str) -> str:
        """The name this ledger already uses for `model` (it may be stored with or without the implicit :latest)."""
        n = self._n(model)
        for ms in self.models.values():
            for k in ms:
                if self._n(k) == n:
                    return k
        return model

    def _conflicting(self, gi: int, model: str) -> list:
        n = self._n(model)
        return [k for k in self.models[gi]
                if frozenset((self._n(k), n)) in self.conflicts or (self._n(k), n) in self.directed]

    def set_external(self, gi: int, mb: int) -> None:
        self.external[gi] = max(0, int(mb))

    def resident(self, model: Optional[str]) -> bool:
        """Is `model` loaded (or about to be) on any GPU? A job on it starts without a load."""
        return bool(model) and any(model in ms for ms in self.models.values())

    def plan(self, spec) -> Optional[Placement]:
        """Can `spec` start right now? Returns a Placement or None.

        Idle (refs == 0) resident models may be evicted, least recently used
        first, if that is what it takes to make room.
        """
        if len(self.free_cores) < spec.cpus:
            return None
        if spec.ram_mb > self.ram_total - self.ram_used:
            return None
        cores = sorted(self.free_cores)[: spec.cpus]
        if not spec.needs_gpu:
            return Placement(cores=cores, gpu=None, warm=True)

        best, best_key = None, None
        for gi in self.gpu_total:
            resident = self.models[gi].get(spec.model) if spec.model else None
            warm = resident is not None
            spill = bool(getattr(spec, "allow_spill", False)) and not warm and bool(spec.model)
            weights = 0 if (warm or not spec.model) else spec.model_vram_mb + self.model_overhead
            need = spec.vram_mb + weights
            free = self.gpu_free(gi)
            evict = []
            if spec.model and not warm and (self.conflicts or self.directed):
                clash = self._conflicting(gi, spec.model)
                if any(self.models[gi][n]["refs"] > 0 for n in clash):
                    continue                    # a busy model that cannot share the card with this one
                evict = [(gi, n) for n in clash]           # idle ones must go, whatever the free space
                free += sum(self.models[gi][n]["mb"] + self.model_overhead for _, n in evict)
            if need > free:
                more = [(gi, n) for n in self._choose_evictions(gi, need - free, spec.model,
                                                                skip={n for _, n in evict})]
                evict += more
                free += sum(self.models[gi][n]["mb"] + self.model_overhead for _, n in more)
            gpu_mb, cpu_mb = None, 0
            if need > free:
                if not spill:
                    continue
                # keep what fits on the GPU, put the rest in RAM
                avail = free - spec.vram_mb - self.model_overhead
                gpu_mb = max(0, min(spec.model_vram_mb, avail))
                if gpu_mb < self.spill_min * spec.model_vram_mb:
                    continue
                # Until the server reports the real split (one reconcile), hold RAM for the WORST split the
                # admission floor allows, not the planned one: the server may put less on the GPU than we
                # hoped, and under-charging RAM would let another job in on memory that is not free.
                cpu_mb = max(spec.model_vram_mb - gpu_mb,
                             int(round(spec.model_vram_mb * (1.0 - self.spill_min))))
                need = free                      # everything the GPU has left is used
            if spill or evict:
                ram_free = self.ram_total - self.ram_used + sum(
                    self.models[gi][n].get("cpu_mb", 0) for _, n in evict)
                if spec.ram_mb + cpu_mb > ram_free:
                    continue
            # prefer: warm model, then fewer evictions, then tightest fit
            key = (not warm, len(evict), cpu_mb, free - need)
            if best_key is None or key < best_key:
                best_key = key
                best = Placement(cores=cores, gpu=gi, evict=evict, warm=warm,
                                 gpu_mb=gpu_mb, cpu_mb=cpu_mb)
        return best

    def _choose_evictions(self, gi: int, deficit: int, keep: Optional[str], skip=()) -> list:
        """Idle models to unload so that `deficit` MB become free.

        Cheapest set that covers the deficit, where a model's cost is its size (reload time grows with it); ties
        go to the set whose members were used longest ago. Plain least-recently-used evicts a small stale model
        first and then still needs the big one: measured on a real run, the 1.4 GB router model was unloaded
        together with the 9 GB chat model although the latter alone was enough, and then reloaded for every
        router job. If even all idle models do not cover the deficit, all of them are returned (the caller then
        decides: wait, or spill).
        """
        idle = sorted((v["last_used"], n, v["mb"] + self.model_overhead) for n, v in self.models[gi].items()
                      if v["refs"] == 0 and n != keep and n not in skip)
        if not idle:
            return []
        loose = [t for t in idle if not self.is_pinned(t[1])]
        if loose and sum(c for _, _, c in loose) >= deficit:
            idle = loose                                    # pinned models go only when nothing else is enough
        if sum(c for _, _, c in idle) < deficit:
            return [n for _, n, _ in idle]
        if len(idle) > 12:                                  # exhaustive search is for the common handful of models
            out, got = [], 0
            for _, n, c in idle:
                out.append(n)
                got += c
                if got >= deficit:
                    break
            return out
        best, best_key = None, None
        for mask in range(1, 1 << len(idle)):
            sel = [idle[i] for i in range(len(idle)) if mask >> i & 1]
            freed = sum(c for _, _, c in sel)
            if freed < deficit:
                continue
            # cost, then fewest models, then the stalest (smallest sum of last_used)
            key = (freed, len(sel), sum(t for t, _, _ in sel))
            if best_key is None or key < best_key:
                best_key, best = key, sel
        return [n for _, n, _ in sorted(best)]

    # -- mutation ----------------------------------------------------------
    def commit(self, job_id: int, spec, pl: Placement, now: float) -> Alloc:
        for gi, name in pl.evict:
            self._drop(gi, name)
        if pl.gpu is not None:
            if spec.model:
                if spec.model not in self.models[pl.gpu]:
                    mb = spec.model_vram_mb if pl.gpu_mb is None else pl.gpu_mb
                    self.models[pl.gpu][spec.model] = {"mb": mb, "refs": 0, "last_used": now}
                    if pl.cpu_mb:                # shared by every job using the model, charged once
                        self.models[pl.gpu][spec.model]["cpu_mb"] = pl.cpu_mb
                        self.models[pl.gpu][spec.model]["total_mb"] = spec.model_vram_mb
                        self.models[pl.gpu][spec.model]["pending"] = True   # RAM figure is a worst case until reconcile
                        self.ram_used += pl.cpu_mb
                m = self.models[pl.gpu][spec.model]
                m["refs"] += 1
                m["last_used"] = now
                m.pop("foreign", None)          # once a job uses it, the scheduler manages it
            self.gpu_extra[pl.gpu] += spec.vram_mb
        self.free_cores -= set(pl.cores)
        self.ram_used += spec.ram_mb
        a = Alloc(job_id=job_id, cores=list(pl.cores), ram_mb=spec.ram_mb,
                  gpu=pl.gpu, vram_mb=spec.vram_mb, model=spec.model,
                  start=now, deadline=now + spec.max_wall_s)
        self.allocs[job_id] = a
        return a

    def release(self, job_id: int, now: float) -> None:
        a = self.allocs.pop(job_id, None)
        if a is None:
            return
        self.free_cores |= set(a.cores)
        self.ram_used -= a.ram_mb
        if a.gpu is not None:
            self.gpu_extra[a.gpu] -= a.vram_mb
            m = self.models[a.gpu].get(a.model) if a.model else None
            if m is not None:
                m["refs"] = max(0, m["refs"] - 1)
                m["last_used"] = now

    def _drop(self, gi: int, name: str):
        m = self.models[gi].pop(name, None)
        if m is not None:
            self.ram_used -= m.get("cpu_mb", 0)
        return m

    def expire_models(self, now: float, ttl: float) -> list:
        """Drop idle models unused for `ttl` seconds. Returns [(gpu, name)]."""
        gone = []
        for gi, ms in self.models.items():
            for name in [n for n, m in ms.items()
                         if m["refs"] == 0 and not m.get("foreign") and not self.is_pinned(n)
                         and now - m["last_used"] >= ttl]:
                self._drop(gi, name)
                gone.append((gi, name))
        return gone

    @staticmethod
    def _norm(name: str) -> str:
        return name if ":" in name else name + ":latest"      # Ollama's implicit tag

    def reconcile(self, server_mb: dict, now: float, adopt: bool = True,
                  resize_tol_mb: int = 64) -> list:
        """Correct the ledger from {model: VRAM MB} as reported by the model server.

        Returns events: ("GONE", name, gpu, mb) | ("ADOPT", name, gpu, mb) |
        ("RESIZE", name, gpu, old_mb, new_mb) | ("OVERCOMMIT", gpu, used, total).
        A model with running users that the server doesn't list yet is left alone:
        jobs load models lazily, so it is probably just starting up.
        Multi-GPU note: the server gives no GPU index, so adopted models go to GPU 0.
        """
        events, seen = [], set()
        srv = {self._norm(n): (n, mb) for n, mb in server_mb.items()}
        for gi, ms in self.models.items():
            for name in list(ms):
                m, key = ms[name], self._norm(name)
                if key not in srv:
                    if m["refs"] == 0 and m.get("loading_until", 0.0) <= now:
                        self._drop(gi, name)
                        events.append(("GONE", name, gi, m["mb"]))
                    continue
                seen.add(key)
                m.pop("loading_until", None)
                real = srv[key][1]
                if abs(real - m["mb"]) > resize_tol_mb:
                    events.append(("RESIZE", name, gi, m["mb"], real))
                    m["mb"] = real
                if "total_mb" in m:              # spilled model: the RAM part follows the real GPU part
                    cpu = max(0, m["total_mb"] - real)
                    self.ram_used += cpu - m["cpu_mb"]
                    m["cpu_mb"] = cpu
                    m.pop("pending", None)
        if adopt and self.gpu_total:
            gi = min(self.gpu_total)
            for key, (name, mb) in srv.items():
                if key not in seen:
                    self.models[gi][name] = {"mb": mb, "refs": 0, "last_used": now, "foreign": True}
                    events.append(("ADOPT", name, gi, mb))
        for gi, total in self.gpu_total.items():
            if self.gpu_used(gi) > total:
                events.append(("OVERCOMMIT", gi, self.gpu_used(gi), total))
        if self.ram_used > self.ram_total:
            events.append(("RAM_OVERCOMMIT", self.ram_used, self.ram_total))
        return events

    def snapshot(self) -> dict:
        return {
            "conflicts": sorted(sorted(c) for c in self.conflicts),
            "directed_conflicts": sorted([r, n] for r, n in self.directed),
            "cpus": {"used": len(self.all_cores) - len(self.free_cores),
                     "total": len(self.all_cores)},
            "ram_mb": {"used": self.ram_used, "total": self.ram_total},
            "gpus": [
                {"index": gi, "total_mb": t, "reserve_mb": self.vram_reserve, "used_mb": self.gpu_used(gi),
                 "job_mb": self.gpu_extra[gi], "external_mb": self.external[gi],
                 "models": [{"name": n, "mb": m["mb"], "refs": m["refs"],
                             "overhead_mb": self.model_overhead, "foreign": bool(m.get("foreign")),
                             "cpu_mb": m.get("cpu_mb", 0), "pending": bool(m.get("pending"))}
                            for n, m in self.models[gi].items()]}
                for gi, t in self.gpu_total.items()
            ],
        }
