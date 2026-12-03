"""Unit tests for ledger, policy and store - no processes, fake clock."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lsched.inventory import from_sim
from lsched.ledger import Ledger
from lsched.policy import Config, estimate_finish, priority, schedule
from lsched.spec import JobSpec, validate
from lsched.store import Job, Store

INV = from_sim("cpus=4,ram=4000,vram=12000")
CFG = Config()
SINV = from_sim("cpus=4,ram=16000,vram=12000")   # roomy RAM for the spill tests


def spec(name="j", **kw):
    kw.setdefault("command", ["true"])
    return JobSpec(name=name, **kw)


def job(jid, s, submit=0.0, **kw):
    return Job(id=jid, spec=s, state="PENDING", submit_ts=submit, **kw)


class EvictionTests(unittest.TestCase):
    """Which idle models are unloaded to make room: the cheapest set that covers the deficit, not plain LRU."""

    def setUp(self):
        self.L = Ledger(from_sim("cpus=4,ram=64000,vram=16384"), model_overhead_mb=150)
        self.t = 0.0

    def warm(self, name, mb):
        """Load `name` through a job and let the job finish, leaving the model resident and idle."""
        s = spec(name, model=name, model_vram_mb=mb, cpus=1, ram_mb=100)
        self.t += 1.0
        self.jid = getattr(self, "jid", 0) + 1
        self.L.commit(self.jid, s, self.L.plan(s), self.t)
        self.L.release(self.jid, self.t + 0.5)

    def evicted(self, name, mb):
        pl = self.L.plan(spec("new", model=name, model_vram_mb=mb, cpus=1, ram_mb=100))
        return None if pl is None else sorted(n for _, n in pl.evict)

    def test_the_stale_small_model_is_not_evicted_when_the_big_one_alone_covers_it(self):
        self.warm("router-1b", 1448)          # older
        self.warm("chat-14b", 9041)           # newer, but the only one whose eviction is enough
        self.assertEqual(self.evicted("nemo", 7145), ["chat-14b"])     # LRU would also have unloaded the 1B

    def test_one_small_model_is_enough_so_the_big_one_stays(self):
        self.warm("chat-14b", 9041)           # older
        self.warm("router-1b", 1448)
        self.assertEqual(self.evicted("tiny", 4500), [])               # 16384 - 9191 - 1598 = 5595 free already
        self.assertEqual(self.evicted("mid", 6500), ["router-1b"])     # deficit ~1055: the 1B covers it, the 14B stays

    def test_nothing_is_evicted_when_it_already_fits(self):
        self.warm("a", 4000)
        self.assertEqual(self.evicted("b", 5000), [])

    def test_cheapest_covering_set_among_several(self):
        self.warm("a", 3000)
        self.warm("b", 2000)
        self.warm("c", 6000)
        # free = 16384 - 11000 - 3*150 = 4934; need 9150 -> deficit 4216: {c} (6150) vs {a,b} (5300): the pair costs less
        self.assertEqual(self.evicted("d", 9000), ["a", "b"])

    def test_all_idle_models_are_returned_when_even_they_do_not_cover_it(self):
        self.warm("a", 3000)
        self.warm("b", 2000)
        pl = self.L.plan(spec("huge", model="huge", model_vram_mb=20000, cpus=1, ram_mb=100))
        self.assertIsNone(pl)                                           # cannot fit: unchanged behaviour
        self.assertEqual(sorted(self.L._choose_evictions(0, 20000, "huge")), ["a", "b"])

    def test_models_with_running_users_are_never_chosen(self):
        s = spec("busy", model="busy", model_vram_mb=9000, cpus=1, ram_mb=100)
        self.L.commit(999, s, self.L.plan(s), 0.0)                      # refs = 1
        self.warm("idle", 3000)
        self.assertIsNone(self.evicted("big", 8000))                    # only the idle one could go; not enough

    def test_ties_go_to_the_least_recently_used(self):
        self.warm("old", 3000)
        self.warm("new", 3000)
        self.warm("pad", 8000)
        self.assertEqual(self.evicted("x", 4000), ["old"])


class AffinityTests(unittest.TestCase):
    """Model-aware ordering: a pending job on an already-loaded model goes first among similar jobs."""

    def setUp(self):
        self.L = Ledger(INV)
        w = spec("warmup", model="m14", model_vram_mb=9000, cpus=1, ram_mb=100)
        self.L.commit(99, w, self.L.plan(w), 0.0)
        self.L.release(99, 1.0)                       # m14 stays loaded and idle
        self.cold = spec("cold", model="nemo", model_vram_mb=7000, cpus=4, ram_mb=100, cls="background")
        self.warm = spec("warm", model="m14", model_vram_mb=9000, cpus=4, ram_mb=100, cls="background")

    def started(self, pending, now=5.0, cfg=None):
        plan = schedule(pending, [], self.L, now, {}, cfg or CFG)
        return [j.id for j, *_ in plan.starts], plan

    def test_warm_model_job_starts_before_an_older_cold_one(self):
        cold, warm = job(1, self.cold, submit=0), job(2, self.warm, submit=3)   # cold is older
        ids, plan = self.started([cold, warm])
        self.assertEqual(ids, [2])                    # only one fits at a time (4 cores each)
        self.assertEqual(plan.boosted, [2])

    def test_off_means_plain_priority_order(self):
        cold, warm = job(1, self.cold, submit=0), job(2, self.warm, submit=3)
        ids, plan = self.started([cold, warm], cfg=Config(affinity_bonus=0))
        self.assertEqual(ids, [1])
        self.assertEqual(plan.boosted, [])

    def test_nothing_changes_when_neither_or_both_models_are_warm(self):
        a = spec("a", model="x", model_vram_mb=1000, cpus=4, ram_mb=100, cls="background")
        b = spec("b", model="y", model_vram_mb=1000, cpus=4, ram_mb=100, cls="background")
        ids, plan = self.started([job(1, a, submit=0), job(2, b, submit=3)])
        self.assertEqual((ids, plan.boosted), ([1], []))                 # neither loaded: oldest first
        ids, plan = self.started([job(1, self.warm, submit=0), job(2, self.warm, submit=3)])
        self.assertEqual((ids, plan.boosted), ([1], []))                 # both warm: oldest first

    def test_jobs_without_a_model_are_never_boosted(self):
        plain = spec("plain", cpus=4, ram_mb=100, cls="background")
        ids, plan = self.started([job(1, plain, submit=0), job(2, self.warm, submit=3)])
        self.assertEqual(ids, [2])                    # the warm one wins on affinity ...
        ids, plan = self.started([job(1, plain, submit=0), job(2, self.cold, submit=3)])
        self.assertEqual((ids, plan.boosted), ([1], []))   # ... but a model-less job gets no boost of its own

    def test_never_crosses_a_class(self):
        svc = spec("svc", model="nemo", model_vram_mb=7000, cpus=4, ram_mb=100, cls="service")
        ids, _ = self.started([job(1, svc, submit=0), job(2, self.warm, submit=0)])
        self.assertEqual(ids, [1])                    # a cold service job still beats a warm background job
        self.assertLess(CFG.affinity_bonus + CFG.age_cap, 500 - 100)

    def test_a_job_that_waited_long_enough_is_not_passed_over(self):
        cold, warm = job(1, self.cold, submit=0), job(2, self.warm, submit=140)
        ids, _ = self.started([cold, warm], now=CFG.affinity_max_wait_s + 1)    # cold has waited > max wait
        self.assertEqual(ids, [1])
        ids, _ = self.started([cold, warm], now=CFG.affinity_max_wait_s - 1)    # not yet
        self.assertEqual(ids, [2])

    def test_a_cold_job_cannot_be_starved_by_a_stream_of_warm_ones(self):
        cold = job(1, self.cold, submit=0)
        won = None
        for t in range(0, 400, 5):                    # a fresh warm job arrives every 5 s
            warm = job(10 + t, self.warm, submit=float(t))
            ids, _ = self.started([cold, warm], now=float(t) + 1)
            if ids == [1]:
                won = t
                break
        self.assertIsNotNone(won)
        self.assertLessEqual(won, CFG.affinity_max_wait_s + 5)

    def test_preemption_decision_ignores_the_boost(self):
        # a boosted background job still cannot preempt anything (background never preempts)
        run_spec = spec("run", cpus=4, ram_mb=100, cls="background")
        L = Ledger(INV)
        w = spec("warmup", model="m14", model_vram_mb=1000, cpus=1, ram_mb=10)
        L.commit(99, w, L.plan(w), 0.0)
        L.release(99, 1.0)
        L.commit(1, run_spec, L.plan(run_spec), 0.0)
        r = job(1, run_spec); r.start_ts = 0.0
        waiting = job(2, spec("w", model="m14", model_vram_mb=1000, cpus=2, ram_mb=10, cls="background"), submit=1)
        plan = schedule([waiting], [r], L, 5.0, {}, CFG)
        self.assertEqual((plan.starts, plan.preempts), ([], []))

    def test_resident_helper(self):
        self.assertTrue(self.L.resident("m14"))
        self.assertFalse(self.L.resident("nemo"))
        self.assertFalse(self.L.resident(None))


class VramReserveTests(unittest.TestCase):
    """A reserve makes the ledger plan against less than the card, to agree with a server that keeps less resident."""

    def ms(self, name, mb, **kw):
        return spec(name, model=name, model_vram_mb=mb, cpus=1, ram_mb=100, **kw)

    def test_the_pair_that_nominally_fits_is_refused_with_a_reserve(self):
        a, b = self.ms("a", 6000), self.ms("b", 5000)              # 11000 of 12000
        L0 = Ledger(INV)
        L0.commit(1, a, L0.plan(a), 0.0)
        self.assertIsNotNone(L0.plan(b))
        L = Ledger(INV, vram_reserve_mb=2000)                      # cap 10000
        L.commit(1, a, L.plan(a), 0.0)
        self.assertIsNone(L.plan(b))

    def test_idle_models_are_evicted_to_stay_inside_the_reserve(self):
        a, b = self.ms("a", 6000), self.ms("b", 5000)
        L = Ledger(INV, vram_reserve_mb=2000)
        L.commit(1, a, L.plan(a), 0.0)
        L.release(1, 1.0)                                          # a idle
        pl = L.plan(b)
        self.assertEqual([n for _, n in pl.evict], ["a"])

    def test_interactive_job_preempts_background_when_only_the_reserve_makes_them_not_fit(self):
        L = Ledger(INV, vram_reserve_mb=2000)
        bg = self.ms("bg", 6000, cls="background")
        L.commit(1, bg, L.plan(bg), 0.0)
        run = job(1, bg); run.start_ts = 0.0
        ia = job(2, self.ms("ia", 5000, cls="interactive"), submit=1)
        plan = schedule([ia], [run], L, 5.0, {}, CFG)
        self.assertEqual(plan.preempts, [(1, 2)])

    def test_snapshot_reports_the_reserve_and_the_planning_cap(self):
        g = Ledger(INV, vram_reserve_mb=2000).snapshot()["gpus"][0]
        self.assertEqual((g["total_mb"], g["reserve_mb"]), (10000, 2000))

    def test_a_reserve_larger_than_the_card_is_harmless(self):
        L = Ledger(INV, vram_reserve_mb=99999)
        self.assertIsNone(L.plan(self.ms("a", 100)))
        plan = schedule([job(1, self.ms("a", 100))], [], L, 0.0, {}, CFG)
        self.assertEqual(plan.starts, [])
        self.assertIn("cannot fit", plan.waiting[1])


class SpillLedgerTests(unittest.TestCase):
    """allow_spill: model_vram_mb is the TOTAL size; what does not fit on the GPU is charged to RAM."""

    def big(self, **kw):
        kw.setdefault("model", "huge")
        kw.setdefault("model_vram_mb", 15000)        # GPU is 12000
        kw.setdefault("ram_mb", 500)
        kw.setdefault("allow_spill", True)
        return spec("big", **kw)

    def test_without_the_flag_a_too_big_model_is_rejected_by_admission(self):
        errs = validate(self.big(allow_spill=False), INV)
        self.assertTrue(errs and "VRAM" in errs[0])

    def test_with_the_flag_it_is_admitted_and_split(self):
        s = self.big(ram_mb=500, model_vram_mb=14000)            # 12000 GPU incl overhead -> ~11850 on GPU
        self.assertEqual(validate(s, SINV), [])
        L = Ledger(SINV, model_overhead_mb=150)
        pl = L.plan(s)
        self.assertIsNotNone(pl)
        self.assertEqual(pl.gpu_mb, 12000 - 150)
        self.assertEqual(pl.cpu_mb, 7000)                          # RAM held for the worst split the 50% floor allows
        L.commit(1, s, pl, 0.0)
        self.assertEqual(L.gpu_used(0), 12000)                    # GPU exactly full, never over
        self.assertEqual(L.ram_used, 500 + pl.cpu_mb)

    def test_ram_part_is_charged_once_for_a_shared_model_and_freed_on_expiry(self):
        s = self.big(model_vram_mb=14000, ram_mb=300)
        L = Ledger(SINV, model_overhead_mb=150)
        pl = L.plan(s)
        cpu = pl.cpu_mb
        L.commit(1, s, pl, 0.0)
        pl2 = L.plan(self.big(model_vram_mb=14000, ram_mb=300))   # warm: no second charge
        self.assertTrue(pl2 is None or pl2.cpu_mb == 0)
        L.release(1, 1.0)
        self.assertEqual(L.ram_used, cpu)                          # model still warm in RAM
        L.expire_models(1000.0, 60.0)
        self.assertEqual(L.ram_used, 0)

    def test_it_waits_when_the_ram_part_does_not_fit(self):
        s = self.big(model_vram_mb=14000, ram_mb=300)
        L = Ledger(SINV, model_overhead_mb=150)
        L.ram_used = 9000                                          # 7000 left, worst-case CPU part 7000 + job 300
        self.assertIsNone(L.plan(s))

    def test_it_waits_when_less_than_the_minimum_share_would_be_on_the_gpu(self):
        s = self.big(model_vram_mb=14000, vram_mb=0)
        L = Ledger(SINV, model_overhead_mb=150)
        L.gpu_extra[0] = 8000                                      # only 4000 free -> 28% of the model
        self.assertIsNone(L.plan(s))

    def test_admission_rejects_a_model_that_could_never_get_half_on_the_gpu(self):
        errs = validate(self.big(model_vram_mb=30000, ram_mb=300), INV)
        self.assertTrue(errs and "fit on the largest GPU" in errs[0])

    def test_idle_models_are_evicted_first_and_their_ram_part_is_returned(self):
        L = Ledger(SINV, model_overhead_mb=150)
        a = self.big(model="a", model_vram_mb=14000, ram_mb=300)
        L.commit(1, a, L.plan(a), 0.0)
        L.release(1, 1.0)
        cpu_a = L.models[0]["a"]["cpu_mb"]
        b = self.big(model="b", model_vram_mb=14000, ram_mb=300)
        pl = L.plan(b)
        self.assertEqual([n for _, n in pl.evict], ["a"])
        L.commit(2, b, pl, 2.0)
        self.assertNotIn("a", L.models[0])
        self.assertEqual(L.ram_used, 300 + L.models[0]["b"]["cpu_mb"])
        self.assertGreater(cpu_a, 0)

    def test_reconcile_corrects_the_split_to_what_the_server_really_loaded(self):
        s = self.big(model_vram_mb=14000, ram_mb=300)
        L = Ledger(SINV, model_overhead_mb=150)
        L.commit(1, s, L.plan(s), 0.0)
        ev = L.reconcile({"huge": 9800}, 5.0)                      # server put less on the GPU than planned
        self.assertEqual([e[0] for e in ev], ["RESIZE"])
        self.assertEqual(L.models[0]["huge"]["mb"], 9800)
        self.assertEqual(L.models[0]["huge"]["cpu_mb"], 14000 - 9800)
        self.assertEqual(L.ram_used, 300 + 14000 - 9800)
        self.assertNotIn("pending", L.models[0]["huge"])

    def test_window_before_reconcile_holds_ram_for_the_worst_split_not_the_hoped_for_one(self):
        """The ledger hopes for 11850 MB on the GPU (CPU 2150); the server then puts only 8000 there (CPU 6000).
        Before reconcile, RAM must already be held for the worst case, or a second job takes memory that is gone."""
        big_ram = Ledger(from_sim("cpus=4,ram=9000,vram=12000"), model_overhead_mb=150)
        s = self.big(model_vram_mb=14000, ram_mb=300)
        big_ram.commit(1, s, big_ram.plan(s), 0.0)
        self.assertTrue(big_ram.models[0]["huge"]["pending"])
        other = spec("o", ram_mb=2800, cpus=1)                     # 9000 - 300 - 7000 = 1700 free in the window
        self.assertIsNone(big_ram.plan(other))                     # waits ...
        big_ram.reconcile({"huge": 8000}, 3.0)                     # ... real CPU part is 6000, 2700 free: still no
        self.assertIsNone(big_ram.plan(other))
        big_ram.reconcile({"huge": 11000}, 4.0)                    # 3000 on CPU -> 5400 free
        self.assertIsNotNone(big_ram.plan(other))

    def test_ram_overcommit_is_flagged_when_the_real_split_needs_more_than_is_there(self):
        L = Ledger(from_sim("cpus=4,ram=4000,vram=12000"), model_overhead_mb=150)
        s = self.big(model_vram_mb=14000, ram_mb=300)
        L.ram_total = 8000
        L.commit(1, s, L.plan(s), 0.0)
        ev = L.reconcile({"huge": 5000}, 3.0)                      # 9000 on CPU + 300 > 8000
        self.assertIn("RAM_OVERCOMMIT", [e[0] for e in ev])

    def test_a_model_that_fits_is_not_split_even_with_the_flag(self):
        s = self.big(model_vram_mb=6000)
        L = Ledger(SINV, model_overhead_mb=150)
        pl = L.plan(s)
        self.assertEqual(pl.cpu_mb, 0)
        L.commit(1, s, pl, 0.0)
        self.assertEqual(L.ram_used, 500)
        self.assertEqual(L.models[0]["huge"]["mb"], 6000)


class LedgerTests(unittest.TestCase):
    def test_basic_fit_and_release(self):
        L = Ledger(INV)
        s = spec(cpus=2, ram_mb=1000)
        pl = L.plan(s)
        L.commit(1, s, pl, 0)
        self.assertEqual(L.ram_used, 1000)
        self.assertIsNone(L.plan(spec(cpus=3)))          # only 2 cores left
        L.release(1, 1)
        self.assertEqual(len(L.free_cores), 4)

    def test_model_weights_are_shared(self):
        L = Ledger(INV)
        a = spec(model="m8", model_vram_mb=5000, vram_mb=1000)
        L.commit(1, a, L.plan(a), 0)
        self.assertEqual(L.gpu_used(0), 6000)
        pl = L.plan(a)
        self.assertTrue(pl.warm)                          # second user: warm
        L.commit(2, a, pl, 1)
        self.assertEqual(L.gpu_used(0), 7000)             # only +1000, not +6000

    def test_idle_model_evicted_but_busy_model_not(self):
        L = Ledger(INV)
        a = spec(model="m8", model_vram_mb=5000, vram_mb=1000)
        big = spec(model="m14", model_vram_mb=9000, vram_mb=1000)
        L.commit(1, a, L.plan(a), 0)
        self.assertIsNone(L.plan(big))                    # m8 in use -> cannot evict
        L.release(1, 1)                                   # m8 now idle but warm
        self.assertIn("m8", L.models[0])
        pl = L.plan(big)
        self.assertEqual(pl.evict, [(0, "m8")])           # idle model is evicted for room
        L.commit(2, big, pl, 2)
        self.assertNotIn("m8", L.models[0])

    def test_model_ttl_expiry(self):
        L = Ledger(INV)
        a = spec(model="m8", model_vram_mb=5000, vram_mb=1000)
        L.commit(1, a, L.plan(a), 0)
        L.release(1, 10)
        self.assertEqual(L.expire_models(20, ttl=30), [])
        self.assertEqual(L.expire_models(41, ttl=30), [(0, "m8")])


class PolicyTests(unittest.TestCase):
    def sched(self, pending, running_jobs, L, now=0.0, usage=None):
        return schedule(pending, running_jobs, L, now, usage or {}, CFG)

    def test_class_priority_order(self):
        L = Ledger(INV)
        bg = job(1, spec(cls="background", cpus=4), submit=0)
        ia = job(2, spec(cls="interactive", cpus=4), submit=5)
        plan = self.sched([bg, ia], [], L, now=6)
        self.assertEqual([j.id for j, *_ in plan.starts], [2])   # interactive first

    def test_fair_share_penalises_heavy_user(self):
        usage = {"heavy": 900.0, "light": 10.0}
        h = job(1, spec(user="heavy"), submit=0)
        l = job(2, spec(user="light"), submit=0)
        self.assertGreater(priority(l, 0, usage, CFG), priority(h, 0, usage, CFG))
        L = Ledger(INV)
        plan = self.sched([h, l], [], L, usage=usage)
        big_h = job(1, spec(user="heavy", cpus=4), submit=0)
        big_l = job(2, spec(user="light", cpus=4), submit=0)
        plan = self.sched([big_h, big_l], [], Ledger(INV), usage=usage)
        self.assertEqual([j.id for j, *_ in plan.starts], [2])

    def test_aging_never_crosses_class(self):
        old_bg = job(1, spec(cls="background"), submit=0)
        new_ia = job(2, spec(cls="interactive"), submit=10_000)
        self.assertLess(priority(old_bg, 10_000, {}, CFG), priority(new_ia, 10_000, {}, CFG))

    def test_backfill_only_when_it_cannot_delay_the_head(self):
        L = Ledger(INV)
        runner_spec = spec(cpus=2, max_wall_s=100)
        run = job(1, runner_spec)
        run.start_ts = 0
        L.commit(1, runner_spec, L.plan(runner_spec), 0)       # leaves 2 cores, frees at t=100
        head = job(2, spec(cpus=4, max_wall_s=50), submit=1)   # needs all 4 cores
        short = job(3, spec(cpus=1, max_wall_s=60), submit=2)  # fits window of 99s
        long_ = job(4, spec(cpus=1, max_wall_s=500), submit=2) # would delay the head
        plan = self.sched([head, short, long_], [run], L, now=1)
        started = {j.id: bf for j, _, bf in plan.starts}
        self.assertIn(3, started)
        self.assertTrue(started[3])                            # flagged as backfilled
        self.assertNotIn(4, started)
        self.assertNotIn(2, started)
        self.assertIn("backfill window", plan.waiting[4])
        self.assertIn(2, plan.eta)                             # head gets an ETA

    def test_long_job_backfills_on_resources_the_head_will_not_get(self):
        L = Ledger(INV)
        r = spec(cpus=2, max_wall_s=100)
        run = job(1, r)
        run.start_ts = 0
        L.commit(1, r, L.plan(r), 0)                            # 2 of 4 cores busy until t=100
        head = job(2, spec(cpus=3, max_wall_s=50), submit=1)    # needs 3: starts at t=100 even if one core is taken
        long_ = job(3, spec(cpus=1, max_wall_s=3600), submit=2) # too long for the window, but harmless
        plan = self.sched([head, long_], [run], L, now=1)
        started = {j.id: bf for j, _, bf in plan.starts}
        self.assertTrue(started.get(3))
        self.assertNotIn(2, started)

    def test_long_job_still_blocked_when_it_would_delay_the_head(self):
        L = Ledger(INV)
        r = spec(cpus=2, max_wall_s=100)
        run = job(1, r)
        run.start_ts = 0
        L.commit(1, r, L.plan(r), 0)
        head = job(2, spec(cpus=4, max_wall_s=50), submit=1)
        long_ = job(3, spec(cpus=1, max_wall_s=3600), submit=2)
        plan = self.sched([head, long_], [run], L, now=1)
        self.assertEqual([j.id for j, _, _ in plan.starts], [])
        cfg = Config(backfill_extra=False)
        L2 = Ledger(INV)
        L2.commit(1, r, L2.plan(r), 0)
        head3 = job(2, spec(cpus=3, max_wall_s=50), submit=1)
        plan = schedule([head3, long_], [run], L2, 1, {}, cfg)       # rule off: harmless job is blocked too
        self.assertEqual(plan.starts, [])

    def test_backfill_can_be_disabled(self):
        L = Ledger(INV)
        r = spec(cpus=3, max_wall_s=100)
        L.commit(1, r, L.plan(r), 0)
        run = job(1, r)
        run.start_ts = 0
        head = job(2, spec(cpus=4), submit=1)
        short = job(3, spec(cpus=1, max_wall_s=5), submit=2)
        cfg = Config(backfill=False)
        plan = schedule([head, short], [run], L, 1, {}, cfg)
        self.assertEqual(plan.starts, [])

    def test_interactive_preempts_minimal_victims(self):
        L = Ledger(INV)
        small = spec(name="small", cpus=1, cls="background", max_wall_s=100)
        other = spec(name="other", cpus=2, cls="background", max_wall_s=100)
        runs = []
        for i, s in ((1, small), (2, other)):
            L.commit(i, s, L.plan(s), 0)
            j = job(i, s)
            j.start_ts = float(i)
            runs.append(j)
        ia = job(3, spec(cls="interactive", cpus=3), submit=5)  # 1 core free, needs 3
        plan = self.sched([ia], runs, L, now=6)
        # releasing only "other" (2 cores) is enough: 1 free + 2 = 3. "small" is spared.
        self.assertEqual(plan.preempts, [(2, 3)])
        self.assertEqual(plan.starts, [])                       # must wait for it to exit

    def test_background_never_preempts_and_non_preemptible_is_safe(self):
        L = Ledger(INV)
        s = spec(cpus=4, cls="background", preemptible=False)
        L.commit(1, s, L.plan(s), 0)
        run = job(1, s)
        run.start_ts = 0
        ia = job(2, spec(cls="interactive", cpus=1), submit=1)
        self.assertEqual(self.sched([ia], [run], L, now=2).preempts, [])   # not preemptible
        s2 = spec(cpus=4, cls="background")
        L2 = Ledger(INV)
        L2.commit(1, s2, L2.plan(s2), 0)
        run2 = job(1, s2)
        run2.start_ts = 0
        bg = job(2, spec(cls="background", cpus=1), submit=1)
        self.assertEqual(self.sched([bg], [run2], L2, now=2).preempts, [])  # bg can't preempt

    def test_preempting_job_reserves_freed_resources(self):
        L = Ledger(INV)
        s = spec(cpus=4, cls="background")
        a = L.commit(1, s, L.plan(s), 0)
        a.preempting = True                                     # already being preempted
        run = job(1, s)
        run.start_ts = 0
        ia = job(2, spec(cls="interactive", cpus=4), submit=1)
        sneaky = job(3, spec(cls="background", cpus=1), submit=1)
        plan = self.sched([ia, sneaky], [run], L, now=2)
        self.assertEqual(plan.starts, [])                       # nothing starts: cores still busy
        self.assertEqual(plan.preempts, [])                     # no duplicate preemption
        self.assertIn(3, plan.waiting)                          # sneaky job can't steal the cores

    def test_unschedulable_job_does_not_block_others(self):
        L = Ledger(INV)
        impossible = job(1, spec(cpus=1, ram_mb=3999, vram_mb=0), submit=0)
        s = spec(cpus=4, ram_mb=3999)
        L.commit(9, s, L.plan(s), 0)                            # hog everything
        run = job(9, s)
        run.start_ts = 0
        plan = self.sched([impossible], [run], L)
        self.assertEqual(plan.starts, [])


class OverheadAndReconcileTests(unittest.TestCase):
    def led(self, overhead=0):
        return Ledger(INV, model_overhead_mb=overhead)

    def test_overhead_is_per_resident_model_not_per_job(self):
        L = self.led(150)
        a = spec(model="m8", model_vram_mb=5000, vram_mb=1000)
        L.commit(1, a, L.plan(a), 0)
        self.assertEqual(L.gpu_used(0), 5000 + 150 + 1000)
        L.commit(2, a, L.plan(a), 1)                       # shares the model: only +KV
        self.assertEqual(L.gpu_used(0), 5000 + 150 + 2000)
        L.release(1, 2)
        L.release(2, 2)
        self.assertEqual(L.gpu_used(0), 5150)               # idle model still costs weights+overhead
        big = spec(model="m14", model_vram_mb=9000, vram_mb=1000)
        pl = L.plan(big)                                    # 9000+150+1000 = 10150 needs m8's 5150
        self.assertEqual(pl.evict, [(0, "m8")])
        L.commit(3, big, pl, 3)
        self.assertEqual(L.gpu_used(0), 10150)

    def test_overhead_can_make_a_borderline_job_not_fit(self):
        tight = spec(model="m", model_vram_mb=11900, vram_mb=50)    # 11950 of 12000
        self.assertIsNotNone(self.led(0).plan(tight))
        self.assertIsNone(self.led(150).plan(tight))

    def test_reconcile_drops_vanished_idle_model_but_not_a_starting_one(self):
        L = self.led()
        s = spec(model="m", model_vram_mb=3000)
        L.commit(1, s, L.plan(s), 0)
        self.assertEqual(L.reconcile({}, 1), [])             # job running, not loaded yet: leave it
        L.release(1, 2)
        self.assertEqual(L.reconcile({}, 3), [("GONE", "m", 0, 3000)])
        self.assertNotIn("m", L.models[0])
        self.assertTrue(L.plan(s).warm is False)             # next job will be cold

    def test_reconcile_adopts_foreign_model_and_it_can_be_evicted_but_never_expires(self):
        L = self.led()
        self.assertEqual(L.reconcile({"someone-elses:7b": 9000}, 0), [("ADOPT", "someone-elses:7b", 0, 9000)])
        self.assertEqual(L.gpu_used(0), 9000)
        self.assertEqual(L.expire_models(10_000, ttl=30), [])           # not ours to expire
        need = spec(model="m8", model_vram_mb=5000, vram_mb=1000)
        self.assertEqual(L.plan(need).evict, [(0, "someone-elses:7b")])  # but evictable on demand

    def test_reconcile_adopt_can_be_turned_off(self):
        L = self.led()
        self.assertEqual(L.reconcile({"x:1b": 100}, 0, adopt=False), [])
        self.assertEqual(L.gpu_used(0), 0)

    def test_reconcile_corrects_a_wrong_declared_size(self):
        L = self.led()
        s = spec(model="m", model_vram_mb=1000)
        L.commit(1, s, L.plan(s), 0)
        self.assertEqual(L.reconcile({"m": 1030}, 1), [])                # within tolerance
        self.assertEqual(L.reconcile({"m": 1500}, 2), [("RESIZE", "m", 0, 1000, 1500)])
        self.assertEqual(L.gpu_used(0), 1500)

    def test_reconcile_matches_implicit_latest_tag(self):
        L = self.led()
        s = spec(model="llama3.2", model_vram_mb=1400)
        L.commit(1, s, L.plan(s), 0)
        self.assertEqual(L.reconcile({"llama3.2:latest": 1400}, 1), [])  # no GONE+ADOPT duplicate
        self.assertEqual(list(L.models[0]), ["llama3.2"])

    def test_reconcile_flags_overcommit(self):
        L = self.led()
        ev = L.reconcile({"a:1": 8000, "b:1": 6000}, 0)                 # 14000 > 12000
        self.assertIn(("OVERCOMMIT", 0, 14000, 12000), ev)


class EtaTests(unittest.TestCase):
    """Progress-based wait estimates (pure functions, fake clock)."""
    NOSAFETY = Config(eta_safety=1.0)

    def mk(self, hist=(), start=0.0, prog0=0.0, jid=1):
        j = job(jid, spec())
        j.start_ts, j.prog0, j.prog_hist = start, prog0, list(hist)
        return j

    def est(self, j, now, cfg=CFG, wall=600):
        return estimate_finish(j, j.start_ts + wall, now, cfg)

    def running(self, L, hist=(), jid=1, wall=600, start=0.0, cpus=4):
        s = spec(cpus=cpus, max_wall_s=wall)
        j = job(jid, s)
        j.start_ts, j.prog_hist = start, list(hist)
        L.commit(jid, s, L.plan(s), start)
        return j

    def test_recent_rate_and_countdown_between_updates(self):
        j = self.mk([(10, 0.2), (20, 0.4)])                    # 0.02 progress/s
        self.assertEqual(self.est(j, 20, self.NOSAFETY), (50.0, "progress"))   # 0.6 left -> 30s
        self.assertEqual(self.est(j, 30, self.NOSAFETY)[0], 50.0)              # no new update: still due at 50
        self.assertAlmostEqual(self.est(j, 20)[0], 20 + 30 * CFG.eta_safety)  # default margin

    def test_one_time_model_load_is_not_counted_as_slowness(self):
        # 10s load, then 0.1 progress every 2s
        j = self.mk([(12, 0.1), (14, 0.2), (16, 0.3)])
        t, _ = self.est(j, 16, self.NOSAFETY)
        self.assertAlmostEqual(t, 30.0)                         # 0.7 left at 0.05/s = 14s -> t=30
        average_based = 16 + (1 - 0.3) / (0.3 / 16)             # what a whole-attempt average would say
        self.assertGreater(average_based, t + 15)

    def test_single_update_falls_back_to_the_attempt_average(self):
        j = self.mk([(100, 0.5)])
        t, basis = self.est(j, 100, self.NOSAFETY)
        self.assertEqual((t, basis), (200.0, "rough"))           # flagged: includes any one-time load

    def test_early_estimate_after_the_blind_period_has_a_wider_margin(self):
        # 3% gained by t=40 (below the 10% trust threshold), two updates, 30s+ running
        j = self.mk([(20, 0.01), (40, 0.03)])                   # 0.001/s -> 970s left
        t, basis = self.est(j, 40, wall=5000)
        self.assertEqual(basis, "early")
        self.assertAlmostEqual(t, 40 + 0.97 / 0.001 * CFG.eta_early_safety)
        self.assertLess(t, 40 + 5000)                           # far tighter than the wall limit

    def test_early_estimate_needs_time_updates_and_a_little_progress(self):
        self.assertEqual(self.est(self.mk([(10, 0.01), (20, 0.03)]), 25, wall=5000)[1], "wall-limit")   # < 30s
        self.assertEqual(self.est(self.mk([(20, 0.03)]), 40, wall=5000)[1], "wall-limit")               # one update
        self.assertEqual(self.est(self.mk([(20, 0.005), (40, 0.01)]), 50, wall=5000)[1], "wall-limit")  # < 2% gained

    def test_early_estimate_gives_way_to_the_normal_one_at_the_trust_threshold(self):
        j = self.mk([(20, 0.05), (40, 0.10)])
        self.assertEqual(self.est(j, 40, wall=5000)[1], "progress")

    def test_early_estimate_never_drives_backfill(self):
        L = Ledger(INV)
        r = self.running(L, hist=[(20, 0.01), (40, 0.03)], wall=5000)
        waiting = job(2, spec("w", cpus=4), submit=10.0)
        plan = schedule([waiting], [r], L, 40.0, {}, CFG)
        self.assertEqual(plan.eta_info[2][0], "early")
        self.assertEqual(plan.eta_upper[2], r.start_ts + 5000)   # guarantees stay wall-limit based

    def test_falls_back_to_the_wall_limit_without_enough_evidence(self):
        for j, now in ((self.mk([]), 100),                      # no progress reported at all
                       (self.mk([(50, 0.05)]), 100),            # too little progress
                       (self.mk([(1.0, 0.5)]), 2.0)):           # observed for too short a time
            self.assertEqual(self.est(j, now), (600.0, "wall-limit"))

    def test_never_later_than_the_wall_limit(self):
        j = self.mk([(100, 0.2)])
        self.assertEqual(estimate_finish(j, 120.0, 100.0, CFG), (120.0, "rough"))   # would be ~575s

    def test_resumed_job_is_rated_on_progress_gained_in_this_attempt(self):
        j = self.mk([(50, 0.6)], prog0=0.4)                     # restarted from 40%; +0.2 in 50s
        self.assertAlmostEqual(self.est(j, 50, self.NOSAFETY)[0], 50 + 100.0)
        self.assertEqual(self.est(self.mk([(50, 0.45)], prog0=0.4), 50)[1], "wall-limit")   # only +0.05

    def test_finished_job_is_due_now(self):
        self.assertEqual(self.est(self.mk([(60, 0.5), (80, 1.0)]), 80)[0], 80.0)

    def test_estimate_counts_down_then_grows_once_the_job_is_overdue(self):
        j = self.mk([(100, 0.5), (110, 0.6)])                   # 0.01/s -> due at 150 (no margin)
        rem = {n: self.est(j, n, self.NOSAFETY)[0] - n for n in (110, 120, 140, 200, 300)}
        self.assertEqual(rem[110], 40.0)
        self.assertLess(rem[120], rem[110])                     # counting down
        self.assertLess(rem[140], rem[120])
        self.assertGreater(rem[200], rem[140])                  # overdue: now it grows ...
        self.assertGreater(rem[300], rem[200])                  # ... and keeps growing while stalled

    def test_recent_window_reacts_to_a_slowdown(self):
        hist = [(10, .1), (20, .2), (30, .3), (40, .4), (70, .5), (100, .6)]   # 10s/step, then 30s/step
        recent = self.est(self.mk(hist), 100, Config(eta_safety=1.0, eta_window_s=20.0))[0]
        everything = self.est(self.mk(hist), 100, Config(eta_safety=1.0, eta_window_s=1000.0))[0]
        self.assertGreater(recent, everything + 15)             # the short window sees the slowdown sooner

    def test_two_updates_are_not_rough_and_the_window_is_time_based(self):
        j = self.mk([(10, 0.2), (20, 0.4)])
        self.assertEqual(self.est(j, 20)[1], "progress")
        # many fine-grained updates: only those within eta_window_s of the last one set the rate
        hist = [(t, 0.01 * t) for t in range(10, 40)] + [(t, 0.39 + 0.002 * (t - 39)) for t in range(40, 100)]
        j = self.mk(hist)                                        # fast, then 5x slower for the last 60s
        recent = self.est(j, 99, Config(eta_safety=1.0, eta_window_s=20.0))[0]
        whole = self.est(j, 99, Config(eta_safety=1.0, eta_window_s=1000.0))[0]
        self.assertGreater(recent, whole + 100)                  # the 20s window sees the slow phase only

    def test_schedule_reports_progress_based_eta_but_keeps_the_wall_limit_as_upper_bound(self):
        L = Ledger(INV)
        run = self.running(L, [(15, 0.25), (30, 0.5)])
        head = job(2, spec(cpus=4), submit=1)
        plan = schedule([head], [run], L, 30.0, {}, CFG)
        self.assertAlmostEqual(plan.eta[2], 30 + 30 * CFG.eta_safety)  # 0.5 left at 1/60 per s -> 30s + margin
        self.assertEqual(plan.eta_upper[2], 600.0)
        self.assertEqual(plan.eta_info[2], ("progress", 1, 0.5))

    def test_no_progress_data_means_eta_equals_the_wall_limit(self):
        L = Ledger(INV)
        run = self.running(L, [])
        plan = schedule([job(2, spec(cpus=4), submit=1)], [run], L, 30.0, {}, CFG)
        self.assertEqual(plan.eta[2], plan.eta_upper[2])
        self.assertEqual(plan.eta_info[2][0], "wall-limit")

    def test_binding_blocker_decides_the_eta(self):
        L = Ledger(INV)
        a = self.running(L, [(15, 0.25), (30, 0.5)], jid=1, cpus=2)     # ~35s left
        b = self.running(L, [], jid=2, cpus=2)                          # no data: up to 600s
        plan = schedule([job(3, spec(cpus=4), submit=1)], [a, b], L, 30.0, {}, CFG)
        self.assertEqual(plan.eta[3], 600.0)                    # needs BOTH gone; B binds
        self.assertEqual(plan.eta_info[3][:2], ("wall-limit", 2))

    def test_estimates_never_change_what_may_backfill(self):
        L = Ledger(INV)
        run = self.running(L, [(15, 0.25), (30, 0.5)], cpus=2)  # estimated to finish in ~35s, limit 570s away
        head = job(2, spec(cpus=4, max_wall_s=50), submit=1)
        ok = job(3, spec(cpus=1, max_wall_s=500), submit=2)     # inside the wall-limit window
        too_long = job(4, spec(cpus=1, max_wall_s=700), submit=2)
        plan = schedule([head, ok, too_long], [run], L, 30.0, {}, CFG)
        self.assertEqual({j.id for j, *_ in plan.starts}, {3})  # the guarantee is still limit-based
        self.assertIn("backfill window", plan.waiting[4])


class AdmissionTests(unittest.TestCase):
    def test_rejects_impossible_requests(self):
        self.assertTrue(validate(spec(cpus=99), INV))
        self.assertTrue(validate(spec(ram_mb=10**6), INV))
        self.assertTrue(validate(spec(model="m", model_vram_mb=20000), INV))
        self.assertTrue(validate(spec(model_vram_mb=100), INV))          # weights without a model
        self.assertTrue(validate(spec(cls="bogus"), INV))
        self.assertTrue(validate(spec(vram_mb=10), from_sim("cpus=2,ram=1000")))  # no GPU at all
        self.assertEqual(validate(spec(cpus=2, ram_mb=500, model="m", model_vram_mb=5000), INV), [])


class StoreTests(unittest.TestCase):
    def test_audit_chain_detects_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            st = Store(Path(d) / "t.db")
            jid = st.submit(spec())
            st.audit("START", jid, {"x": 1})
            st.audit("END", jid, {"state": "COMPLETED"})
            self.assertEqual(st.verify_audit(), (True, None))
            raw = sqlite3.connect(Path(d) / "t.db")
            raw.execute("UPDATE audit SET detail=? WHERE event='START'", (json.dumps({"x": 2}),))
            raw.commit()
            ok, bad = st.verify_audit()
            self.assertFalse(ok)
            self.assertEqual(bad, 2)

    def test_audit_chain_detects_deleted_row(self):
        with tempfile.TemporaryDirectory() as d:
            st = Store(Path(d) / "t.db")
            jid = st.submit(spec())
            st.audit("START", jid, {})
            st.audit("END", jid, {})
            raw = sqlite3.connect(Path(d) / "t.db")
            raw.execute("DELETE FROM audit WHERE event='START'")
            raw.commit()
            self.assertFalse(st.verify_audit()[0])

    def test_usage_decays(self):
        with tempfile.TemporaryDirectory() as d:
            st = Store(Path(d) / "t.db")
            st.add_usage("a", 100.0, now=0, halflife=10)
            self.assertAlmostEqual(st.usage(10, 10)["a"], 50.0, places=3)
            st.add_usage("a", 100.0, now=10, halflife=10)
            self.assertAlmostEqual(st.usage(10, 10)["a"], 150.0, places=3)


class DirectedConflictScheduleTests(unittest.TestCase):
    """The audited v16.1 run: the 7B tagger idled ~92 s behind the 14B reviewer although both fit."""

    def setUp(self):
        self.L = Ledger(from_sim("cpus=4,ram=64000,vram=16384"), model_overhead_mb=150)
        self.L.add_conflict("qwen2.5:7b", "qwen2.5:14b", newcomer="qwen2.5:14b")    # measured: only this order breaks
        self.rev = spec("reviewer", model="qwen2.5:14b", model_vram_mb=9041, cls="background", cpus=1, ram_mb=100)
        self.tag = spec("tagger", model="qwen2.5:7b", model_vram_mb=4535, cls="background", cpus=1, ram_mb=100)
        self.chat = spec("chat", model="qwen2.5:14b", model_vram_mb=9041, cls="interactive", cpus=1, ram_mb=100)

    def test_tagger_starts_beside_a_running_reviewer(self):
        self.L.commit(1, self.rev, self.L.plan(self.rev), 0.0)
        run = job(1, self.rev); run.start_ts = 0.0
        plan = schedule([job(2, self.tag, submit=1)], [run], self.L, 5.0, {}, CFG)
        self.assertEqual([s_[0].id for s_ in plan.starts], [2])
        self.assertEqual(plan.preempts, [])

    def test_chat_on_a_warm_14b_does_not_disturb_the_tagger(self):
        self.L.commit(1, self.rev, self.L.plan(self.rev), 0.0)
        self.L.commit(2, self.tag, self.L.plan(self.tag), 1.0)
        r1 = job(1, self.rev); r1.start_ts = 0.0
        r2 = job(2, self.tag); r2.start_ts = 1.0
        plan = schedule([job(3, self.chat, submit=4)], [r1, r2], self.L, 5.0, {}, CFG)
        self.assertEqual(plan.preempts, [])
        self.assertEqual([s_[0].id for s_ in plan.starts], [3])

    def test_chat_on_a_cold_14b_preempts_a_running_tagger(self):
        self.L.commit(1, self.tag, self.L.plan(self.tag), 0.0)
        r = job(1, self.tag); r.start_ts = 0.0
        plan = schedule([job(3, self.chat, submit=4)], [r], self.L, 5.0, {}, CFG)
        self.assertEqual(plan.preempts, [(1, 3)])

    def test_tagger_backfills_beside_chat_while_the_summarizer_waits(self):
        """v17.1 audit: the tagger restarted only after each chat. Its 3600 s limit never fit the window, yet the
        summarizer (nemo) could still start beside it once the chat's 14B is released."""
        summ = spec("summarizer", model="mistral-nemo", model_vram_mb=7500, cls="background", cpus=1, ram_mb=100)
        self.L.commit(1, self.chat, self.L.plan(self.chat), 0.0)
        chat_run = job(1, self.chat); chat_run.start_ts = 0.0
        plan = schedule([job(2, summ, submit=1), job(3, self.tag, submit=2)], [chat_run], self.L, 5.0, {}, CFG)
        started = {j.id: bf for j, _, bf in plan.starts}
        self.assertEqual(started, {3: True})
        # and with the rule off, the old behaviour: tagger waits behind the summarizer
        plan = schedule([job(2, summ, submit=1), job(3, self.tag, submit=2)], [chat_run], self.L, 5.0, {},
                        Config(backfill_extra=False, **{k: getattr(CFG, k) for k in ("min_run_s", "protect_after_preempts")}))
        self.assertEqual(plan.starts, [])


if __name__ == "__main__":
    unittest.main()
