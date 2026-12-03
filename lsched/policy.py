"""Scheduling policy: priority, fair-share, backfill and preemption.

`schedule()` is a pure function of (pending jobs, running allocations, ledger,
time, usage). It touches no processes and no database, which is what makes the
policy unit-testable with a fake clock.

Algorithm (one pass over the pending queue in priority order):

  * Keep two views of the machine: `real` (what is free *now*) and `virt`
    (what will be free once jobs that are already being preempted exit, plus
    reservations made earlier in this pass).
  * A job that fits `virt` is reserved there; if it also fits `real` it starts.
  * A job that doesn't fit may preempt lower-priority *preemptible* running
    jobs (minimal victim set). Their resources are reserved for it in `virt`
    so nobody can sneak in while they checkpoint.
  * If preemption can't help, the job becomes the "shadow" head: we compute
    the earliest time it could start from running jobs' wall-clock limits, and
    later jobs may only backfill if they fit now AND will finish before then
    (EASY-style backfill, so the big job is never starved by small ones).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .spec import CLASS_BASE


@dataclass
class Config:
    tick_s: float = 0.25
    age_rate: float = 0.2          # priority points per second waiting
    age_cap: float = 80.0          # < class gap, so aging never crosses classes
    fs_weight: float = 60.0        # max fair-share penalty
    usage_halflife_s: float = 300.0
    preempt_margin: float = 200.0  # victim must be this much lower priority
    backfill: bool = True
    backfill_extra: bool = True    # EASY's second rule: a job whose wall limit is too long may still backfill if it
    #                                leaves the blocked head job's earliest start unchanged (it only uses resources the
    #                                head would not get at that time anyway). Without it, a background job with the
    #                                default 3600 s limit almost never backfills (v17.1 audit: tagger idle beside chat)
    model_ttl_s: float = 30.0      # how long an idle model stays warm
    preload_refresh_s: float = 60.0    # v17.5: how often preloaded models get their keep_alive re-asserted / are re-loaded if lost (0 = off)
    tolerance: float = 0.05        # slack before RAM/VRAM limits trigger a kill
    gpu_cost_weight: float = 4.0   # usage cost of 1 GiB VRAM vs 1 core
    vram_reserve_mb: float = 0.0       # VRAM never planned on; see Ledger (the model server may keep less resident than the card holds)
    model_overhead_mb: float = 0.0     # per resident model (CUDA context); ~150 measured on real GPU
    reconcile_every_s: float = 5.0     # compare ledger with the model server; None = never
    alert_cmd: Optional[str] = None    # run this (shell-split) on an alert; kind and JSON arrive as LSCHED_ALERT_KIND / LSCHED_ALERT_JSON
    alert_wait_s: float = 300.0        # a request that waited this long raises a 'slow_request' alert
    alert_every_s: float = 300.0       # at most one alert per kind this often
    audit_retention_days: float = 30.0 # older audit rows are archived and removed hourly; 0 = keep everything
    maintenance_every_s: float = 3600.0
    unload_grace_s: float = 15.0       # after an unload, ignore the model in /api/ps this long (the server lists it a few seconds longer)
    reconcile_adopt: bool = True       # adopt models loaded outside the scheduler (evictable)
    eta_min_progress: float = 0.10     # progress gained in this attempt before we trust a rate
    eta_min_elapsed_s: float = 3.0     # ... and seconds of observation
    eta_safety: float = 1.05           # inflate progress-based remaining time; 1.05 from 3 real long runs (cool x2, warm x1), see README
    eta_early_after_s: float = 30.0    # time-based trigger: after this long running ...
    eta_early_min_progress: float = 0.02   # ... and this much progress (>= 2 updates), give an "early" estimate
    eta_early_safety: float = 1.25     # wider margin for it (the rate is still settling; early runs were ~15% optimistic)
    use_yield_hint: bool = True        # extend the preemption grace to an agent's reported time-to-yield ...
    drain_margin_s: float = 2.0        # ... plus this margin ...
    drain_max_s: float = 30.0          # ... but never beyond this (a hint is a promise the agent may not keep)
    hint_stale_s: float = 5.0          # a hint older than this is ignored
    affinity_bonus: float = 30.0       # ordering boost for a pending job whose model is already loaded (0 = off) ...
    affinity_max_wait_s: float = 150.0  # ... which a job that has waited this long also gets, so nobody is starved
    eta_window_s: float = 20.0         # recent-rate window over progress updates (excludes one-time model load)
    pause_coresident: bool = False     # while an interactive job with a model runs on a GPU, freeze (SIGSTOP) the lower-class
    #                                    model jobs that share that GPU and keep their VRAM; thaw them (SIGCONT) when it ends.
    #                                    Memory is not the issue here, GPU compute and bandwidth are (a decoding 7B slows a 14B's load/first token)
    pause_max_s: float = 120.0         # never freeze one job longer than this in one stretch (anti-starvation)
    min_run_s: float = 0.0             # anti-thrash: a job that started less than this long ago is not preempted (0 = off).
    #                                    Measured: with a conflict between the tagger's and the chat model, the tagger was
    #                                    preempted 6-7 times and finished 250 s later; a minimum run time bounds the churn
    protect_after_preempts: int = 0    # a job already preempted this many times is no longer a victim (0 = off): the waiting
    #                                    higher-class job then waits for it, which bounds how often one job can be pushed aside
    watch_external_vram: bool = False  # opt-in: treat VRAM used by other programs (nvidia-smi minus what the model server reports) as unavailable
    external_min_mb: int = 256         # smaller differences are noise (allocator slack, driver reservations)
    fence_max_s: float = 60.0          # a job preempted for a waiting job is held back until that job has started (or this long;
    #                                    0 = off). Without it the requeued victim restarts at once into the room it just freed
    #                                    and is preempted again (measured in v17: 20 restarts in 8 s, then FAILED by max_requeues)
    learn_conflicts: bool = False      # opt-in: remember pairs the server evicted behind the ledger's back (see Daemon._learn_from_gone).
    #                                    OFF by default since v16.1: Ollama also drops small idle models (the 1B router) as collateral when a big
    #                                    one loads, and the learner then blamed the one newcomer and blocked the router for ~100 s per chat
    learn_window_s: float = 60.0       # a model must have been loaded this recently to be blamed for evicting another


@dataclass
class Plan:
    starts: list = field(default_factory=list)     # [(Job, Placement, backfilled)]
    preempts: list = field(default_factory=list)   # [(victim_id, beneficiary_id)]
    waiting: dict = field(default_factory=dict)    # job_id -> human reason
    eta: dict = field(default_factory=dict)        # job_id -> best-estimate start ts (progress-based where possible)
    eta_upper: dict = field(default_factory=dict)  # job_id -> start ts if every blocker used its full wall limit
    eta_info: dict = field(default_factory=dict)   # job_id -> (basis, blocker_id, blocker_progress)
    boosted: list = field(default_factory=list)    # job ids ordered ahead of their plain priority by model affinity


def priority(job, now: float, usage: dict, cfg: Config) -> float:
    spec = job.spec
    total = sum(usage.values())
    share = usage.get(spec.user, 0.0) / total if total > 0 else 0.0
    age = max(0.0, now - job.submit_ts)
    return (CLASS_BASE[spec.cls] + spec.priority
            + min(age * cfg.age_rate, cfg.age_cap)
            - cfg.fs_weight * share)


def running_priority(job) -> float:
    return CLASS_BASE[job.spec.cls] + job.spec.priority


def estimate_finish(job, deadline: float, now: float, cfg: Config):
    """Projected end time of a RUNNING job -> (finish_ts, basis).

    `job.prog_hist` holds (time, progress) each time the job's progress rose in this attempt.
      * rate: with >= 2 updates, the recent rate over the updates of the last `eta_window_s` seconds
        (at least the last two). That leaves out the one-time model load that precedes the first
        update, which an average over the whole attempt would count as slowness (measured: 2-7x
        overestimates). With a single update we can only use the attempt average, which includes
        the load: basis "rough" (pessimistic). Agents that report progress often avoid this state.
      * anchor: the estimate counts down from the last update, finish = t_last + remaining/rate*safety,
        so it keeps shrinking between coarse updates instead of freezing.
      * overdue: if the job is later than its own pace, we no longer trust the pace and keep the
        estimate half the overdue time ahead of now, so a stalled job's estimate grows.
      * never past the wall-limit deadline. Not enough evidence yet (< eta_min_progress gained or
        < eta_min_elapsed_s observed), or no progress reports at all: basis "wall-limit".
    A job that slows down gradually (thermal throttling) is under-estimated; eta_safety and the
    short window absorb part of that.
    """
    start, hist = job.start_ts, job.prog_hist
    if start is None or not hist:
        return deadline, "wall-limit"
    t_last, p_last = hist[-1]
    gained = p_last - job.prog0
    early = False
    if gained < cfg.eta_min_progress or now - start < cfg.eta_min_elapsed_s:
        # blind period: too little progress to trust the rate. After a while, with a few updates,
        # give a wider "early" estimate instead of falling back to the wall limit.
        if (len(hist) >= 2 and gained >= cfg.eta_early_min_progress and now - start >= cfg.eta_early_after_s
                and hist[-1][0] > hist[0][0]):
            early = True
        else:
            return deadline, "wall-limit"
    if p_last >= 1.0:
        return now, "progress"
    w = [pt for pt in hist if pt[0] >= t_last - cfg.eta_window_s]
    if len(w) < 2:
        w = hist[-2:]
    basis = "progress"
    if len(w) >= 2 and w[-1][0] > w[0][0] and w[-1][1] > w[0][1]:
        rate = (p_last - w[0][1]) / (t_last - w[0][0])
    else:                                    # a single update: only the whole-attempt average exists
        rate = (p_last - job.prog0) / max(t_last - start, 1e-6)
        basis = "rough"
    if early:
        basis = "early"
    finish = t_last + (1.0 - p_last) / rate * (cfg.eta_early_safety if early else cfg.eta_safety)
    finish = max(finish, now + 0.5 * max(0.0, now - t_last))
    return min(max(finish, now), deadline), basis


def _shadow_time(spec, virt, now, finish_of=None):
    """Earliest time `spec` could start, releasing running jobs in order of finish time.
    Returns (time, id of the job whose release made it fit) or (None, None)."""
    finish_of = finish_of or (lambda a: a.deadline)
    c = virt.clone()
    for a in sorted(c.allocs.values(), key=finish_of):
        c.release(a.job_id, now)
        if c.plan(spec):
            return max(finish_of(a), now), a.job_id
    return None, None


def _find_victims(job, virt, running, now, cfg, prio_new):
    spec = job.spec
    if spec.cls == "background":
        return None                       # background never preempts anything
    cands = [r for r in running
             if r.spec.preemptible and r.id in virt.allocs
             and not virt.allocs[r.id].preempting
             and running_priority(r) + cfg.preempt_margin <= prio_new
             and (cfg.min_run_s <= 0 or r.start_ts is None or now - r.start_ts >= cfg.min_run_s)
             and (cfg.protect_after_preempts <= 0 or r.requeues < cfg.protect_after_preempts)]
    cands.sort(key=lambda r: (running_priority(r), -(r.start_ts or 0)))
    c = virt.clone()
    chosen = []
    for r in cands:
        c.release(r.id, now)
        chosen.append(r.id)
        if c.plan(spec):
            break
    else:
        return None
    for vid in list(chosen):              # prune victims that turned out unnecessary
        t = virt.clone()
        for other in chosen:
            if other != vid:
                t.release(other, now)
        if t.plan(spec):
            chosen.remove(vid)
    return chosen


def schedule(pending, running, ledger, now, usage, cfg: Config) -> Plan:
    real = ledger.clone()
    virt = ledger.clone()
    for jid, a in list(virt.allocs.items()):
        if a.preempting:                   # on its way out: count as free
            virt.release(jid, now)

    prios = {j.id: priority(j, now, usage, cfg) for j in pending}
    # Model affinity: among jobs of similar priority, prefer one whose model is already loaded - it starts
    # without a load and without evicting anything. The boost is small (below the class gap and below the
    # aging cap), used for ordering only (never for the preemption decision), and a job that has waited
    # `affinity_max_wait_s` gets it too, so a job on a cold model cannot be passed over forever.
    def order_prio(j):
        if cfg.affinity_bonus <= 0 or not j.spec.model:
            return prios[j.id]
        warm = ledger.resident(j.spec.model) or now - j.submit_ts >= cfg.affinity_max_wait_s
        return prios[j.id] + (cfg.affinity_bonus if warm else 0.0)
    ordered = sorted(pending, key=lambda j: (-order_prio(j), j.submit_ts, j.id))
    plan = Plan()
    plain = sorted(pending, key=lambda j: (-prios[j.id], j.submit_ts, j.id))
    plan.boosted = [j.id for j in ordered if plain.index(j) > ordered.index(j)]
    shadow_set, shadow, shadow_job, shadow_spec = False, None, None, None
    est = {}                               # running job id -> (projected finish, basis)
    by_id = {j.id: j for j in running}
    for jid, a in virt.allocs.items():
        if jid in by_id:
            est[jid] = estimate_finish(by_id[jid], a.deadline, now, cfg)

    for job in ordered:
        spec = job.spec
        pv = virt.plan(spec)
        if pv is None:
            victims = _find_victims(job, virt, running, now, cfg, prios[job.id])
            if victims:
                for v in victims:
                    virt.release(v, now)
                    plan.preempts.append((v, job.id))
                virt.commit(job.id, spec, virt.plan(spec), now)   # reserve for it
                plan.waiting[job.id] = f"waiting for preemption of #{','.join(map(str, victims))}"
                continue
            if not shadow_set:
                # `shadow` (wall limits) is a guarantee and is what backfill must respect;
                # the progress-based time is only a better guess, used for the message.
                shadow, _ = _shadow_time(spec, virt, now)
                shadow_set, shadow_job, shadow_spec = shadow is not None, job.id, spec
                if shadow is None:
                    plan.waiting[job.id] = "cannot fit even on an empty machine"
                else:
                    best, blocker = _shadow_time(
                        spec, virt, now, finish_of=lambda a: est.get(a.job_id, (a.deadline, ""))[0])
                    plan.eta_upper[job.id] = shadow
                    plan.eta[job.id] = best
                    basis = est.get(blocker, (None, "wall-limit"))[1]
                    prog = (by_id[blocker].prog_hist[-1][1] if by_id[blocker].prog_hist
                            else by_id[blocker].progress) if blocker in by_id else 0.0
                    plan.eta_info[job.id] = (basis, blocker, prog)
                    plan.waiting[job.id] = "waiting for resources"
            else:
                plan.waiting[job.id] = f"waiting for resources (behind #{shadow_job})"
            continue

        backfilled = False
        if shadow_set:
            window = shadow - now
            fits_window = spec.max_wall_s <= window
            if cfg.backfill and not fits_window and cfg.backfill_extra and shadow_spec is not None:
                c = virt.clone()                      # would the head still start at `shadow` with this job in place?
                c.commit(job.id, spec, pv, now)
                t2, _ = _shadow_time(shadow_spec, c, now)
                fits_window = t2 is not None and t2 <= shadow + 1e-6
            if not cfg.backfill or not fits_window:
                plan.waiting[job.id] = (f"blocked behind #{shadow_job}: wall limit "
                                        f"{spec.max_wall_s:.0f}s > backfill window {window:.0f}s")
                continue
            backfilled = True
        virt.commit(job.id, spec, pv, now)
        pr = real.plan(spec)
        if pr is None:
            plan.waiting[job.id] = "reserved; waiting for preempted jobs to exit"
            continue
        real.commit(job.id, spec, pr, now)
        plan.starts.append((job, pr, backfilled))
    return plan
