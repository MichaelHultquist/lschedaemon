"""End-to-end tests: real processes, real daemon loop, simulated hardware."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lsched.daemon import Daemon
from lsched.inventory import from_sim
from lsched.policy import Config
from lsched.spec import JobSpec

AGENT = str(ROOT / "examples" / "sim_agent.py")


def agent(*args):
    return [sys.executable, AGENT, *map(str, args)]


class Harness(unittest.TestCase):
    SIM = "cpus=4,ram=4000,vram=12000"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        home = Path(self.tmp.name)
        from_sim(self.SIM).save(home / "inventory.json")
        self.d = Daemon(home, Config(tick_s=0.1, model_ttl_s=60, fence_max_s=float(os.environ.get("FENCE", "60"))))
        self.st = self.d.store

    def tearDown(self):
        self.d.shutdown()
        self.tmp.cleanup()

    def submit(self, name, cmd, **kw):
        return self.st.submit(JobSpec(name=name, command=cmd, **kw))

    def drive(self, cond, timeout=30.0):
        end = time.time() + timeout
        while time.time() < end:
            self.d.tick()
            if cond():
                return
            time.sleep(0.1)
        self.fail("timed out; queue:\n" + "\n".join(
            f"#{j.id} {j.spec.name} {j.state} {j.reason} {j.note}" for j in self.st.list()))

    def done(self, *ids):
        return lambda: all(self.st.get(i).state in
                           ("COMPLETED", "FAILED", "KILLED", "CANCELLED") for i in ids)

    def events(self, name=None):
        rows = self.st.audit_rows()
        return [(r["event"], r["job_id"], json.loads(r["detail"])) for r in rows
                if name is None or r["event"] == name]


class EnforcementTests(Harness):
    def test_normal_job_completes_and_reports_usage(self):
        j = self.submit("ok", agent("--steps", 4, "--step-s", 0.1), ram_mb=200)
        self.drive(self.done(j))
        job = self.st.get(j)
        self.assertEqual(job.state, "COMPLETED")
        self.assertEqual(job.tokens, 40)
        self.assertGreater(job.peak_ram_mb, 1)
        self.assertGreater(self.st.usage(time.time(), 300)["default"], 0)

    def test_ram_overuse_is_killed(self):
        j = self.submit("hog", agent("--steps", 50, "--alloc-mb", 300), ram_mb=100)
        self.drive(self.done(j))
        job = self.st.get(j)
        self.assertEqual(job.state, "KILLED")
        self.assertTrue(job.reason.startswith("ram"), job.reason)

    def test_vram_overuse_reported_by_job_is_killed(self):
        j = self.submit("vram", agent("--steps", 50, "--vram-report", 4000),
                        vram_mb=1000, model="m", model_vram_mb=2000)
        self.drive(self.done(j))
        self.assertTrue(self.st.get(j).reason.startswith("vram"))

    def test_token_budget(self):
        j = self.submit("tok", agent("--steps", 100, "--step-s", 0.05, "--tokens-per-step", 20),
                        max_tokens=100)
        self.drive(self.done(j))
        job = self.st.get(j)
        self.assertEqual(job.state, "KILLED")
        self.assertTrue(job.reason.startswith("tokens"))

    def test_tool_call_budget(self):
        j = self.submit("tools", agent("--steps", 100, "--step-s", 0.05, "--tool-calls-per-step", 2),
                        max_tool_calls=10)
        self.drive(self.done(j))
        self.assertTrue(self.st.get(j).reason.startswith("tool_calls"))

    def test_stuck_job_detected_even_though_it_heartbeats(self):
        j = self.submit("stuck", agent("--steps", 50, "--step-s", 0.1, "--stall-after", 2),
                        stuck_after_s=1.5)
        self.drive(self.done(j))
        job = self.st.get(j)
        self.assertEqual(job.state, "KILLED")
        self.assertTrue(job.reason.startswith("stuck"), job.reason)

    def test_wall_limit(self):
        j = self.submit("slow", agent("--steps", 100, "--step-s", 0.2), max_wall_s=1.0)
        self.drive(self.done(j))
        self.assertTrue(self.st.get(j).reason.startswith("wall_limit"))

    def test_non_zero_exit_is_failed(self):
        j = self.submit("bad", [sys.executable, "-c", "import sys; sys.exit(3)"])
        self.drive(self.done(j))
        job = self.st.get(j)
        self.assertEqual((job.state, job.reason), ("FAILED", "exit code 3"))

    def test_cancel_running_and_pending(self):
        run = self.submit("long", agent("--steps", 100, "--step-s", 0.2), cpus=4)
        wait = self.submit("waiting", agent("--steps", 1), cpus=4)
        self.drive(lambda: self.st.get(run).state == "RUNNING")
        self.st.request_cancel(wait)
        self.st.request_cancel(run)
        self.drive(self.done(run, wait))
        self.assertEqual(self.st.get(run).state, "CANCELLED")
        self.assertEqual(self.st.get(wait).state, "CANCELLED")
        self.assertEqual(len(self.d.live), 0)

    def test_dependencies(self):
        a = self.submit("a", agent("--steps", 2, "--step-s", 0.1))
        b = self.submit("b", agent("--steps", 1, "--step-s", 0.1), depends_on=[a])
        self.drive(self.done(a, b))
        starts = {jid: r["ts"] for r in self.st.audit_rows()
                  if r["event"] == "START" for jid in [r["job_id"]]}
        ends = {r["job_id"]: r["ts"] for r in self.st.audit_rows() if r["event"] == "END"}
        self.assertGreaterEqual(starts[b], ends[a])

    def test_failed_dependency_fails_dependents(self):
        a = self.submit("a", [sys.executable, "-c", "import sys; sys.exit(1)"])
        b = self.submit("b", agent("--steps", 1), depends_on=[a])
        self.drive(self.done(a, b))
        self.assertEqual(self.st.get(b).state, "FAILED")
        self.assertIn("dependency", self.st.get(b).reason)

    def test_audit_chain_intact_after_everything(self):
        j = self.submit("x", agent("--steps", 2, "--step-s", 0.1))
        self.drive(self.done(j))
        self.assertEqual(self.st.verify_audit(), (True, None))


class ResourceTests(Harness):
    def test_warm_model_is_reused_and_vram_is_shared(self):
        kw = dict(model="m8", model_vram_mb=5000, vram_mb=1000)
        a = self.submit("a", agent("--steps", 10, "--step-s", 0.2), **kw)
        b = self.submit("b", agent("--steps", 10, "--step-s", 0.2), **kw)
        self.drive(lambda: len(self.d.live) == 2)
        g = self.d.ledger.snapshot()["gpus"][0]
        self.assertEqual(g["used_mb"], 7000)               # 5000 weights once + 2x1000
        self.assertEqual(g["models"][0]["refs"], 2)
        warm = {jid: det["model_warm"] for _, jid, det in self.events("START")}
        self.assertEqual((warm[a], warm[b]), (False, True))
        self.drive(self.done(a, b))

    def test_preempt_checkpoint_requeue_resume(self):
        bg = self.submit("bg", agent("--steps", 20, "--step-s", 0.2, "--load-s", 0.2,
                                     "--ckpt-every", 100),     # only checkpoints on preempt
                         cls="background", model="big", model_vram_mb=10000, vram_mb=1000,
                         grace_s=5)
        self.drive(lambda: self.st.get(bg).progress >= 0.2)
        ia = self.submit("ia", agent("--steps", 3, "--step-s", 0.1, "--load-s", 0.1),
                         cls="interactive", model="small", model_vram_mb=5000, vram_mb=1000)
        self.drive(self.done(ia, bg), timeout=40)

        self.assertEqual(self.st.get(ia).state, "COMPLETED")
        job = self.st.get(bg)
        self.assertEqual(job.state, "COMPLETED")
        self.assertEqual(job.requeues, 1)
        names = [e for e, jid, _ in self.events() if jid == bg]
        self.assertEqual(names[:3], ["SUBMIT", "MODEL_LOAD", "START"])
        self.assertIn("PREEMPT", names)
        self.assertIn("REQUEUE", names)
        # interactive job started before bg resumed
        t = {(r["event"], r["job_id"], json.loads(r["detail"]).get("attempt")): r["ts"]
             for r in self.st.audit_rows()}
        self.assertLess(t[("START", ia, 1)], t[("START", bg, 2)])
        # the resumed attempt continued from the checkpoint, not from zero
        log = (Path(self.tmp.name) / "jobs" / str(bg) / "stdout.log").read_text()
        self.assertIn("attempt 1] preempted at step", log)
        resumed = [l for l in log.splitlines() if "attempt 2] start step=" in l][0]
        self.assertNotIn("step=0/", resumed)
        # token budget is cumulative across requeues: 20 steps * 10 tokens, no double counting
        self.assertEqual(job.tokens, 200)

    def test_non_preemptible_job_is_never_preempted(self):
        bg = self.submit("keep", agent("--steps", 8, "--step-s", 0.2), cls="background",
                         model="big", model_vram_mb=10000, vram_mb=1000, preemptible=False)
        self.drive(lambda: self.st.get(bg).state == "RUNNING")
        ia = self.submit("ia", agent("--steps", 1, "--load-s", 0.1), cls="interactive",
                         model="small", model_vram_mb=5000, vram_mb=1000)
        self.drive(self.done(ia, bg), timeout=40)
        self.assertEqual(self.events("PREEMPT"), [])
        self.assertEqual(self.st.get(bg).requeues, 0)

    def test_backfill_runs_small_job_while_big_one_waits(self):
        hog = self.submit("hog", agent("--steps", 20, "--step-s", 0.2), cpus=3, max_wall_s=30)
        head = self.submit("head", agent("--steps", 1), cpus=4, max_wall_s=10)
        small = self.submit("small", agent("--steps", 2, "--step-s", 0.1), cpus=1, max_wall_s=5)
        self.drive(self.done(small), timeout=20)
        self.assertEqual(self.st.get(head).state, "PENDING")   # head still waiting
        self.assertEqual(self.st.get(hog).state, "RUNNING")
        starts = {jid: det for _, jid, det in self.events("START")}
        self.assertTrue(starts[small]["backfilled"])
        self.drive(self.done(hog, head), timeout=40)

    def test_daemon_restart_requeues_orphans(self):
        j = self.submit("orphan", agent("--steps", 100, "--step-s", 0.2))
        self.drive(lambda: self.st.get(j).state == "RUNNING")
        old_proc = self.d.live[j].proc
        d2 = Daemon(Path(self.tmp.name), Config(tick_s=0.1))      # simulates a restart
        self.assertEqual(d2.store.get(j).state, "PENDING")
        self.assertIn("daemon restart", d2.store.get(j).reason)
        # the orphan was SIGKILLed (here we are still its parent, so we can reap it)
        self.assertEqual(old_proc.wait(timeout=3), -9)
        self.d.live.clear()
        d2.shutdown()


class YieldTests(Harness):
    """Item-boundary yield + yield hint: a draining agent is not killed mid-step by a short grace."""

    def run_preempt(self, agent_flags, grace=0.5, steps=6, step_s=1.5, tweak=None):
        if tweak:
            tweak(self.d.cfg)
        bg = self.submit("bg", agent("--steps", steps, "--step-s", step_s, "--load-s", 0.1, "--ckpt-every", 100,
                                     *agent_flags),
                         cls="background", model="big", model_vram_mb=10000, vram_mb=1000, grace_s=grace)
        self.drive(lambda: self.st.get(bg).progress >= 0.3, timeout=30)
        ia = self.submit("ia", agent("--steps", 1, "--step-s", 0.1, "--load-s", 0.1), cls="interactive",
                         model="small", model_vram_mb=5000, vram_mb=1000)
        notes = set()

        def both_done():
            n = self.st.get(ia).note or ""
            if "hard stop" in n or "expected to yield" in n:
                notes.add(n)
            return self.st.get(ia).state in ("COMPLETED", "FAILED") and self.st.get(bg).state in ("COMPLETED", "FAILED", "KILLED")
        self.drive(both_done, timeout=60)
        log = (Path(self.tmp.name) / "jobs" / str(bg) / "stdout.log").read_text()
        pre = [json.loads(r["detail"]) for r in self.st.audit_rows() if r["event"] == "PREEMPT"]
        return bg, ia, log, pre, notes

    def test_drain_with_a_hint_finishes_the_step_even_when_grace_is_shorter(self):
        bg, ia, log, pre, notes = self.run_preempt(["--drain", "--hint"])
        j = self.st.get(bg)
        self.assertEqual((j.state, self.st.get(ia).state), ("COMPLETED", "COMPLETED"))
        self.assertEqual(self.events("PREEMPT_TIMEOUT"), [])                  # never killed
        self.assertIsNotNone(pre[0]["yield_in_s"])
        self.assertGreater(pre[0]["grace_effective_s"], 0.5)                  # extended past the declared grace
        self.assertIn("yielded after step", log)                              # stopped at a step boundary ...
        self.assertNotIn("preempted at step", log)                            # ... not in the middle of one
        self.assertEqual(j.requeues, 1)
        self.assertEqual(j.tokens, 60)                                        # 6 steps x 10, none redone or lost
        self.assertTrue(any("expected to yield" in n for n in notes), notes)  # the waiting job is told

    def test_without_a_hint_the_declared_grace_applies_and_the_agent_is_killed(self):
        bg, ia, log, pre, notes = self.run_preempt(["--drain"])
        self.assertEqual(pre[0]["yield_in_s"], None)
        self.assertEqual(pre[0]["grace_effective_s"], 0.5)
        self.assertTrue(self.events("PREEMPT_TIMEOUT"))                       # step longer than grace, no hint: killed
        self.assertTrue(any("hard stop" in n and "expected to yield" not in n for n in notes), notes)

    def test_extension_is_capped_by_drain_max(self):
        bg, ia, log, pre, _ = self.run_preempt(["--drain", "--hint"], step_s=8.0, steps=3,
                                               tweak=lambda c: setattr(c, "drain_max_s", 3.0))
        self.assertEqual(pre[0]["grace_effective_s"], 3.0)                    # hint (up to 8 s) + margin, capped
        self.assertTrue(self.events("PREEMPT_TIMEOUT"))

    def test_hint_can_be_switched_off(self):
        bg, ia, log, pre, _ = self.run_preempt(["--drain", "--hint"], tweak=lambda c: setattr(c, "use_yield_hint", False))
        self.assertEqual(pre[0]["grace_effective_s"], 0.5)

    def test_stale_or_missing_hints_are_ignored_and_fresh_ones_count_down(self):
        from types import SimpleNamespace
        lv = SimpleNamespace(hint=(100.0, 5.0))
        self.assertAlmostEqual(self.d._yield_remaining(lv, 102.0), 3.0)       # 5 s promised 2 s ago
        self.assertEqual(self.d._yield_remaining(lv, 106.0), None)           # older than hint_stale_s
        self.assertEqual(self.d._yield_remaining(lv, 99.0), 5.0)             # clock skew never makes it longer
        self.assertEqual(self.d._yield_remaining(SimpleNamespace(hint=None), 1.0), None)

    def run_workload_agent(self, mode):
        sys.path.insert(0, str(ROOT / "tests"))
        import fake_ollama
        srv, url = fake_ollama.start(models={"big:14b": 9000, "small:1b": 500}, capacity_mb=16384,
                                     tok_by_model={"big:14b": 0.05})
        old = os.environ.get("LSCHED_OLLAMA_URL")
        os.environ["LSCHED_OLLAMA_URL"] = url
        try:
            data = Path(self.tmp.name) / "wl"
            cmd = [sys.executable, str(ROOT / "examples" / "workload_agent.py"), "--role", "summarizer", "--model", "big:14b",
                   "--label", "sum", "--workdir", str(data), "--n", "5", "--num-predict", "40", "--yield", mode]
            bg = self.st.submit(JobSpec(name="sum", command=cmd, cls="background", model="big:14b", model_vram_mb=9000,
                                        vram_mb=100, grace_s=0.5, max_wall_s=120))
            self.drive(lambda: self.st.get(bg).progress >= 0.25, timeout=30)
            ia = self.submit("ia", agent("--steps", 1, "--step-s", 0.1, "--load-s", 0.1), cls="interactive",
                             model="small", model_vram_mb=5000, vram_mb=1000)
            self.drive(lambda: self.st.get(ia).state == "COMPLETED" and self.st.get(bg).state == "COMPLETED", timeout=90)
            ev = [json.loads(l) for l in (data / "events.jsonl").read_text().splitlines()]
            out = [json.loads(l)["idx"] for l in (data / "summaries.jsonl").read_text().splitlines()]
            return bg, ev, out
        finally:
            srv.shutdown()
            if old is None:
                os.environ.pop("LSCHED_OLLAMA_URL", None)
            else:
                os.environ["LSCHED_OLLAMA_URL"] = old

    def test_workload_agent_item_mode_redoes_nothing(self):
        bg, ev, out = self.run_workload_agent("item")
        kinds = [e["event"] for e in ev]
        self.assertEqual(self.st.get(bg).state, "COMPLETED")
        self.assertIn("yielded", kinds)
        self.assertNotIn("preempted", kinds)                       # never aborted mid-item
        self.assertEqual(self.events("PREEMPT_TIMEOUT"), [])
        self.assertEqual(kinds.count("first_token"), 5)            # one stream per item: nothing was redone
        self.assertEqual(sorted(out), [0, 1, 2, 3, 4])             # every item exactly once

    def test_workload_agent_abort_mode_redoes_the_interrupted_item(self):
        bg, ev, out = self.run_workload_agent("abort")
        kinds = [e["event"] for e in ev]
        self.assertEqual(self.st.get(bg).state, "COMPLETED")
        self.assertIn("preempted", kinds)
        self.assertNotIn("yielded", kinds)
        self.assertGreater(kinds.count("first_token"), 5)          # the aborted item streamed again after resume
        self.assertEqual(sorted(out), [0, 1, 2, 3, 4])


class AffinityEndToEndTests(Harness):
    """One core, 12 GB card: jobs run one at a time, so the order is the whole story."""
    SIM = "cpus=1,ram=4000,vram=12000"

    def scenario(self, bonus):
        self.d.cfg.affinity_bonus = bonus
        run = self.submit("run", agent("--steps", 6, "--step-s", 0.1), model="m14", model_vram_mb=9000, vram_mb=100,
                          ram_mb=100, cls="background")
        self.drive(lambda: len(self.d.live) == 1)             # m14 is running; the next two queue behind it
        cold = self.submit("cold", agent("--steps", 3, "--step-s", 0.1), model="nemo", model_vram_mb=7000,
                           vram_mb=100, ram_mb=100, cls="background")
        time.sleep(0.2)
        warm = self.submit("warm", agent("--steps", 3, "--step-s", 0.1), model="m14", model_vram_mb=9000,
                           vram_mb=100, ram_mb=100, cls="background")
        self.drive(self.done(run, cold, warm))
        starts = [jid for _, jid, _ in self.events("START")]
        loads = [det.get("model") for _, _, det in self.events("MODEL_LOAD")]
        return run, cold, warm, starts, loads

    def test_the_warm_model_job_goes_first_and_the_card_loads_one_model_fewer(self):
        run, cold, warm, starts, loads = self.scenario(30.0)
        self.assertEqual(starts, [run, warm, cold])
        self.assertEqual(loads, ["m14", "nemo"])               # m14 is never evicted and reloaded
        warm_flag = {jid: det["model_warm"] for _, jid, det in self.events("START")}
        self.assertTrue(warm_flag[warm])

    def test_without_affinity_the_older_job_goes_first_and_m14_is_loaded_twice(self):
        run, cold, warm, starts, loads = self.scenario(0.0)
        self.assertEqual(starts, [run, cold, warm])
        self.assertEqual(loads, ["m14", "nemo", "m14"])


class VramReserveEndToEndTests(Harness):
    """12 GB card, 6 GB background model running, 4 GB interactive model wanted: 10 GB nominally fits."""
    SIM = "cpus=4,ram=4000,vram=12000"
    RESERVE = 0.0

    def setUp(self):
        super().setUp()
        self.d.shutdown()
        self.d = Daemon(Path(self.tmp.name), Config(tick_s=0.1, model_ttl_s=60, vram_reserve_mb=self.RESERVE))
        self.st = self.d.store

    def scenario(self):
        bg = self.submit("bg", agent("--steps", 20, "--step-s", 0.2, "--load-s", 0.1, "--ckpt-every", 100),
                         cls="background", model="big", model_vram_mb=6000, vram_mb=100, grace_s=5)
        self.drive(lambda: self.st.get(bg).progress >= 0.2)
        ia = self.submit("ia", agent("--steps", 3, "--step-s", 0.1, "--load-s", 0.1),
                         cls="interactive", model="small", model_vram_mb=4000, vram_mb=100)
        self.drive(self.done(ia, bg), timeout=60)
        return bg, ia

    def test_without_a_reserve_both_run_together(self):
        bg, ia = self.scenario()
        self.assertEqual(self.events("PREEMPT"), [])
        self.assertEqual(self.st.get(bg).requeues, 0)

    def test_with_a_reserve_the_interactive_job_preempts_the_background_one(self):
        type(self).RESERVE = 3000.0
        try:
            self.setUp()
            bg, ia = self.scenario()
        finally:
            type(self).RESERVE = 0.0
        self.assertEqual(len(self.events("PREEMPT")), 1)
        self.assertEqual(self.st.get(bg).requeues, 1)
        self.assertEqual(self.st.get(ia).state, "COMPLETED")
        self.assertEqual(self.st.get(bg).state, "COMPLETED")


class PauseCoresidentTests(Harness):
    """12 GB card: a 3 GB background model and a 4 GB interactive model both fit, so nothing is preempted for memory.
    With cfg.pause_coresident the background job is frozen while the interactive one runs, to leave the GPU to it."""
    SIM = "cpus=4,ram=4000,vram=12000"

    def setUp(self):
        super().setUp()
        self.d.shutdown()
        self.d = Daemon(Path(self.tmp.name), Config(tick_s=0.1, model_ttl_s=60, pause_coresident=True))
        self.st = self.d.store

    def bg_running(self, **kw):
        bg = self.submit("bg", agent("--steps", 40, "--step-s", 0.1, "--load-s", 0.1, "--ckpt-every", 100),
                         cls="background", model="small", model_vram_mb=3000, vram_mb=100, **kw)
        self.drive(lambda: self.st.get(bg).progress >= 0.1)
        return bg

    def chat(self, steps=30, model="chat", mb=4000):
        return self.submit("ia", agent("--steps", steps, "--step-s", 0.1, "--load-s", 0.1),
                           cls="interactive", model=model, model_vram_mb=mb, vram_mb=100)

    def proc_state(self, jid):
        try:
            with open(f"/proc/{self.st.get(jid).pid}/stat") as f:
                s = f.read()
            return s[s.rindex(")") + 2:].split()[0]
        except (OSError, TypeError):
            return None

    def test_the_background_job_is_frozen_during_the_interactive_job_and_thawed_after(self):
        bg = self.bg_running()
        ia = self.chat()
        self.drive(lambda: self.events("PAUSE"))
        self.assertEqual(self.events("PAUSE")[0][1], bg)
        self.assertEqual(self.events("PAUSE")[0][2]["for_job"], ia)
        end = time.time() + 2
        while self.proc_state(bg) != "T" and time.time() < end:
            time.sleep(0.02)
        self.assertEqual(self.proc_state(bg), "T")                       # really stopped, not merely marked
        self.assertEqual(self.st.get(ia).state, "RUNNING")
        self.assertIn("paused", self.st.get(bg).note or "")
        self.drive(self.done(ia, bg), timeout=40)
        self.assertEqual(self.st.get(bg).state, "COMPLETED")
        self.assertEqual(self.st.get(bg).requeues, 0)                    # frozen, not preempted: nothing reloaded or redone
        self.assertEqual(self.events("PREEMPT"), [])
        res = self.events("RESUME")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0][2]["why"], "interactive job finished")
        self.assertGreater(res[0][2]["paused_s"], 0.5)
        self.assertIsNone(self.st.get(bg).note)

    def test_off_by_default(self):
        self.d.cfg.pause_coresident = False
        bg = self.bg_running()
        ia = self.chat(steps=10)
        self.drive(self.done(ia, bg), timeout=40)
        self.assertEqual(self.events("PAUSE"), [])
        self.assertEqual(Config().pause_coresident, False)

    def test_only_lower_class_model_jobs_on_the_same_gpu_are_frozen(self):
        cpu = self.submit("cpu-only", agent("--steps", 40, "--step-s", 0.1), cls="background")        # no model
        svc = self.submit("svc", agent("--steps", 40, "--step-s", 0.1, "--load-s", 0.1), cls="service",
                          model="svc", model_vram_mb=1000, vram_mb=100)                                # not preemptible
        self.drive(lambda: self.st.get(svc).progress >= 0.1)
        ia = self.chat(steps=12)
        ia2 = self.submit("ia2", agent("--steps", 12, "--step-s", 0.1, "--load-s", 0.1), cls="interactive",
                          model="chat2", model_vram_mb=2000, vram_mb=100)                              # same class as ia
        self.drive(self.done(ia, ia2, cpu, svc), timeout=40)
        self.assertEqual(self.events("PAUSE"), [])

    def test_frozen_time_is_not_held_against_the_job(self):
        """Without the exemption, stuck_after / hb_timeout would kill a job that was frozen for over a second, and the
        wall limit would count the frozen time."""
        bg = self.bg_running(stuck_after_s=1.0, hb_timeout_s=1.0, max_wall_s=6.5)
        ia = self.chat(steps=30)                                          # ~3.5 s: the job is frozen for well over 1 s
        self.drive(self.done(ia, bg), timeout=40)
        self.assertEqual(self.events("KILL"), [])
        self.assertEqual(self.st.get(bg).state, "COMPLETED")
        self.assertGreater(self.events("RESUME")[0][2]["paused_s"], 1.5)

    def test_a_frozen_job_can_still_be_preempted(self):
        """SIGUSR1 stays pending on a stopped process, so the daemon must thaw it before asking it to checkpoint."""
        bg = self.bg_running()
        ia1 = self.chat(steps=40)
        self.drive(lambda: self.events("PAUSE"))
        ia2 = self.submit("ia2", agent("--steps", 5, "--step-s", 0.1, "--load-s", 0.1), cls="interactive",
                          model="big", model_vram_mb=7000, vram_mb=100)             # 3 + 4 + 7 GB > 12 GB: bg must go
        self.drive(self.done(ia1, ia2, bg), timeout=60)
        self.assertEqual([e[1] for e in self.events("PREEMPT")], [bg])
        self.assertIn("preempted", [e[2]["why"] for e in self.events("RESUME")])
        self.assertEqual(self.st.get(bg).state, "COMPLETED")
        self.assertGreaterEqual(self.st.get(bg).requeues, 1)
        self.assertEqual(self.events("PREEMPT_TIMEOUT"), [])               # it exited on SIGUSR1, was not killed

    def test_a_freeze_never_lasts_longer_than_the_cap(self):
        self.d.cfg.pause_max_s = 0.6
        bg = self.bg_running()
        ia = self.chat(steps=40)                                           # ~4.5 s
        self.drive(self.done(ia, bg), timeout=40)
        self.assertEqual(len(self.events("PAUSE")), 1)                     # not frozen again within the same stretch
        res = self.events("RESUME")
        self.assertEqual(len(res), 1)
        self.assertTrue(res[0][2]["why"].startswith("pause cap"), res)
        self.assertEqual(self.st.get(bg).state, "COMPLETED")


class EtaAccuracyTests(Harness):
    """Predicted wait (the queue note) vs the wait that actually happened, with real processes."""

    NOTE = __import__("re").compile(r"~(\d+)s \(#\d+ is (\d+)% done(?:, rough)?\); at most (\d+)s|up to (\d+)s \(wall limit")

    def sample_waits(self, runner_args, wall=300, **runner_kw):
        a = self.submit("runner", agent(*runner_args), cpus=4, max_wall_s=wall, **runner_kw)
        b = self.submit("waiter", agent("--steps", 1, "--step-s", 0.1, "--load-s", 0), cpus=4)
        samples = []                       # (t, predicted_s or None, upper_s, progress_pct or None)
        end = time.time() + 60
        while time.time() < end and self.st.get(b).state == "PENDING":
            self.d.tick()
            note = self.st.get(b).note or ""
            m = self.NOTE.search(note)
            if m:
                now = time.time()
                if m.group(1) is not None:
                    samples.append((now, float(m.group(1)), float(m.group(3)), float(m.group(2))))
                else:
                    samples.append((now, None, float(m.group(4)), None))
            time.sleep(0.1)
        self.assertNotEqual(self.st.get(b).state, "PENDING", "waiter never started")
        t_start = self.st.get(b).first_start_ts
        self.drive(self.done(a, b))
        return samples, t_start

    def test_estimate_converges_and_is_far_better_than_the_wall_limit(self):
        samples, t_start = self.sample_waits(["--steps", 12, "--step-s", 0.5, "--load-s", 0])   # ~6s of work
        early = [s for s in samples if s[1] is None]
        late = [s for s in samples if s[1] is not None]
        self.assertTrue(early, "expected wall-limit messages before any progress was reported")
        self.assertTrue(all(s[2] >= 250 for s in early))        # 'up to ~300s' while nothing is known
        self.assertGreaterEqual(len(late), 5)
        # every prediction is bounded by the guarantee, and the guarantee is true
        for t, pred, upper, prog in late:
            self.assertLessEqual(pred, upper)
            self.assertGreaterEqual(upper, t_start - t)
        # accuracy once the job is at least half way
        half = [s for s in late if s[3] >= 50]
        self.assertTrue(half)
        for t, pred, upper, prog in half:
            actual = t_start - t
            self.assertLessEqual(abs(pred - actual), max(2.0, 0.5 * actual),
                                 f"predicted {pred}s, actual {actual:.1f}s at {prog}% progress")
        # and the estimate is much closer than the old wall-limit estimate (~300s) would have been
        err_new = sum(abs(p - (t_start - t)) for t, p, u, g in half) / len(half)
        err_old = sum(abs(u - (t_start - t)) for t, p, u, g in half) / len(half)
        self.assertLess(err_new * 20, err_old)

    def test_one_time_model_load_does_not_inflate_the_estimate(self):
        # 4s cold model load (progress stays at 0 meanwhile), then 12 steps of 0.5s. An average over
        # the whole attempt overestimated this by 2-6x; the recent-rate estimator must not.
        samples, t_start = self.sample_waits(["--steps", 12, "--step-s", 0.5, "--load-s", 4],
                                             model="m1", model_vram_mb=1000)
        late = [s for s in samples if s[1] is not None and s[3] >= 25]
        self.assertGreaterEqual(len(late), 5)
        for t, pred, upper, prog in late:
            actual = t_start - t
            self.assertLessEqual(abs(pred - actual), max(1.5, 0.5 * actual),
                                 f"predicted {pred}s, actual {actual:.1f}s at {prog}% progress")

    def test_estimate_counts_down_between_coarse_progress_updates(self):
        # one progress update per 2s step: in between, the predicted remaining time must fall steadily
        samples, t_start = self.sample_waits(["--steps", 6, "--step-s", 2.0, "--load-s", 0])
        by_prog = {}
        for t, pred, upper, prog in samples:
            if pred is not None:
                by_prog.setdefault(prog, []).append(pred)
        counted = [v for v in by_prog.values() if len(v) >= 4]
        self.assertTrue(counted, "no progress level lasted long enough to observe")
        self.assertTrue(any(v[0] > v[-1] for v in counted))     # it fell within a single progress level
        self.assertTrue(all(v == sorted(v, reverse=True) for v in counted))   # and never went up

    def test_ollama_agent_reports_progress_inside_a_prompt_so_a_cold_load_does_not_poison_the_estimate(self):
        sys.path.insert(0, str(ROOT / "tests"))
        import fake_ollama
        fake_ollama.LOAD_S, fake_ollama.TOK_S = 4.0, 0.03          # 4s cold load, then ~1s per 32-token prompt
        srv, url = fake_ollama.start(models={"m1": 500})
        try:
            cmd = [sys.executable, str(ROOT / "examples" / "ollama_agent.py"), "--model", "m1", "--prompts", 4,
                   "--num-predict", 32, "--url", url]
            a = self.submit("agent", [str(x) for x in cmd], cpus=4, max_wall_s=300, model="m1", model_vram_mb=500)
            b = self.submit("waiter", agent("--steps", 1, "--step-s", 0.1, "--load-s", 0), cpus=4)
            samples, end = [], time.time() + 60
            while time.time() < end and self.st.get(b).state == "PENDING":
                self.d.tick()
                m = self.NOTE.search(self.st.get(b).note or "")
                if m and m.group(1) is not None:
                    samples.append((time.time(), float(m.group(1)), float(m.group(2))))
                time.sleep(0.1)
            t_start = self.st.get(b).first_start_ts
            self.drive(self.done(a, b))
        finally:
            srv.shutdown()
            fake_ollama.LOAD_S, fake_ollama.TOK_S = 0.4, 0.03
        self.assertGreaterEqual(len(samples), 5)
        for t, pred, prog in samples:
            actual = t_start - t
            if actual >= 1.0:                                       # every estimate shown, incl. the first one
                self.assertLessEqual(abs(pred - actual), max(1.5, 0.5 * actual),
                                     f"predicted {pred}s, actual {actual:.1f}s at {prog}% progress")

    def _ratios_under_drift(self, window_s):
        """predicted/actual remaining for a job whose every step is 2% slower than the last (~2.2x slower by the end)"""
        self.d.cfg.eta_window_s = window_s
        samples, t_start = self.sample_waits(
            ["--steps", 40, "--step-s", 0.1, "--load-s", 0, "--drift", 0.02], wall=300)
        late = [s for s in samples if s[1] is not None and s[3] >= 25 and t_start - s[0] >= 0.8]
        self.assertGreaterEqual(len(late), 8)
        for t, pred, upper, prog in samples:
            self.assertGreaterEqual(upper, t_start - t - 0.5)       # the 'at most' bound never lies
        return [pred / (t_start - t) for t, pred, upper, prog in late]

    def test_long_job_on_a_card_that_keeps_slowing_is_mildly_optimistic_and_a_short_window_helps(self):
        def med(xs):
            xs = sorted(xs)
            return xs[len(xs) // 2]
        whole = self._ratios_under_drift(1000.0)       # rate averaged over everything seen so far
        recent = self._ratios_under_drift(0.8)         # rate over the last ~0.8s of updates only
        self.assertTrue(all(0.4 <= r <= 1.6 for r in whole), whole)    # bounded: never wildly wrong
        self.assertLess(med(whole), 1.0)                               # documented: slowing => optimistic
        self.assertGreater(med(recent), med(whole) + 0.03)             # the recent-rate window is closer to the truth

    def test_a_job_that_slows_down_is_underestimated_then_caught_up(self):
        # Models thermal throttling: the second half runs 3x slower than the first.
        samples, t_start = self.sample_waits(
            ["--steps", 12, "--step-s", 0.3, "--load-s", 0, "--slow-after", 6, "--slow-factor", 3])
        late = [s for s in samples if s[1] is not None]
        self.assertGreaterEqual(len(late), 5)
        for t, pred, upper, prog in late:
            self.assertGreaterEqual(upper, t_start - t)         # the guarantee never breaks
        mid = [s for s in late if 45 <= s[3] <= 60]
        end = [s for s in late if s[3] >= 85]
        if mid and end:                                          # documented limitation: slowdown is not foreseen
            under_mid = (t_start - mid[0][0]) - mid[0][1]
            under_end = max((t_start - e[0]) - e[1] for e in end)
            self.assertGreater(under_mid, 0.5)                   # it really was optimistic at the half-way point
            self.assertLess(under_end, under_mid)                # but the error shrinks as the job progresses


class SpillThroughRealAdapterTests(Harness):
    SIM = "cpus=4,ram=12000,vram=12000"
    """The real OllamaAdapter against a fake server that reports a model only 80% on the GPU."""

    def setUp(self):
        super().setUp()
        sys.path.insert(0, str(ROOT / "tests"))
        import fake_ollama
        self.fake = fake_ollama
        self.srv, self.url = fake_ollama.start(models={"huge:32b": 13000, "small:1b": 500}, capacity_mb=16384,
                                               frac={"huge:32b": 0.80})
        from lsched.adapters.ollama import OllamaAdapter
        self.ad = OllamaAdapter(self.url)
        self.d.adapter = self.ad
        self.d.cfg.reconcile_every_s = 0.2

    def tearDown(self):
        self.srv.shutdown()
        super().tearDown()

    def test_a_real_spill_is_audited_and_the_ledger_follows_the_gpu_part_only(self):
        self.ad.load("huge:32b")
        for _ in range(8):
            self.d.tick()
            time.sleep(0.25)
        ev = self.events("MODEL_PARTIAL_OFFLOAD")
        self.assertEqual([(d["model"], d["percent_on_gpu"]) for _, _, d in ev], [("huge:32b", 80)])
        led = {e for e, *_ in self.events() if e.startswith("LEDGER_")}
        self.assertIn("LEDGER_ADOPT", led)                          # hand-loaded model adopted ...
        snap = self.d.ledger.snapshot()
        used = snap["gpus"][0]["used_mb"] if "gpus" in snap else self.d.ledger.gpu_used(0)
        self.assertAlmostEqual(used, 10400 + self.d.cfg.model_overhead_mb, delta=200)   # ... at its GPU part (80% of 13000)

    def test_admission_rejects_the_full_size_but_accepts_the_gpu_part_declared_with_ram(self):
        from lsched.spec import validate
        inv = self.d.inv
        full = validate(JobSpec(name="x", command=["true"], model="huge:32b", model_vram_mb=13000), inv)
        part = validate(JobSpec(name="x", command=["true"], model="huge:32b", model_vram_mb=10400, ram_mb=600 + 2600), inv)
        self.assertTrue(full and "VRAM" in full[0])
        self.assertEqual(part, [])

    def test_job_on_a_spilled_model_runs_and_cpu_part_can_be_reserved_in_ram(self):
        j = self.submit("spill", agent("--steps", 2, "--step-s", 0.2, "--load-s", 0), model="huge:32b",
                        model_vram_mb=10400, ram_mb=600 + 2600)
        self.drive(self.done(j))
        self.assertEqual(self.st.get(j).state, "COMPLETED")
        self.assertEqual(self.d.ledger.ram_used, 0)                 # released afterwards

    def test_second_job_cannot_use_ram_the_spilled_model_is_about_to_take(self):
        """Window before reconcile: RAM is held for the worst split, so a RAM-hungry second job waits, then runs
        once reconcile shows how much the spilled part really takes."""
        self.d.cfg.reconcile_every_s = 5.0                          # keep the window open
        j1 = self.submit("blind", agent("--steps", 40, "--step-s", 0.25, "--load-s", 0), model="huge:32b",
                         model_vram_mb=13000, allow_spill=True, ram_mb=600)
        self.drive(lambda: self.st.get(j1).state == "RUNNING", 10)
        m = self.d.ledger.models[0]["huge:32b"]
        self.assertTrue(m.get("pending"))
        held = self.d.ledger.ram_used
        self.assertEqual(held, 600 + 6500)                          # worst case: 50% of 13000
        j2 = self.submit("hungry", agent("--steps", 1, "--step-s", 0.1, "--load-s", 0), ram_mb=6000)
        for _ in range(6):
            self.d.tick()
            time.sleep(0.1)
        self.assertEqual(self.st.get(j2).state, "PENDING")          # 12000 - 7100 = 4900 < 6000
        self.ad.load("huge:32b")
        self.d.cfg.reconcile_every_s = 0.2
        self.drive(lambda: self.st.get(j2).state in ("RUNNING", "COMPLETED"), 15)   # real CPU part 2600 -> 8800 free
        self.assertNotIn("pending", self.d.ledger.models[0]["huge:32b"])

    def test_blind_spill_declaration_is_corrected_by_reconcile_and_matches_the_server(self):
        """Declare the FULL size with allow_spill, no calibration: the ledger starts from a guess
        (all that fits) and reconcile moves it to what the server really put on the GPU."""
        j = self.submit("blind", agent("--steps", 14, "--step-s", 0.25, "--load-s", 0), model="huge:32b",
                        model_vram_mb=13000, allow_spill=True, ram_mb=600, vram_mb=0)
        self.drive(lambda: self.st.get(j).state == "RUNNING", 10)
        self.ad.load("huge:32b")                                    # the job's agent would do this
        self.d.cfg.reconcile_every_s = 0.2
        end = time.time() + 10
        while time.time() < end and not self.events("LEDGER_RESIZE"):
            self.d.tick()
            time.sleep(0.25)
        m = self.d.ledger.models[0]["huge:32b"]
        self.assertAlmostEqual(m["mb"], 10400, delta=100)           # server: 80% of 13000 on the GPU
        self.assertAlmostEqual(m["cpu_mb"], 2600, delta=100)
        self.assertEqual(self.d.ledger.ram_used, 600 + m["cpu_mb"])
        self.drive(self.done(j))
        self.assertEqual(self.st.get(j).state, "COMPLETED")

class FenceTests(Harness):
    """A job preempted for a waiting job must not restart into the room it just freed (v17 livelock)."""
    SIM = "cpus=4,ram=4000,vram=12000"

    def test_requeued_victim_is_held_until_the_beneficiary_has_started(self):
        # two victims: `fast` stops at once, `slow` finishes a 2 s step first. The waiting job needs all 4 cores, so it
        # starts only when the slow one has left; meanwhile the fast one's core is free and it would restart into it
        # (and be preempted again, and again) unless it is held back.
        fast = self.submit("fast", agent("--steps", 400, "--step-s", 0.05), ram_mb=200, cls="background", grace_s=5)
        slow = self.submit("slow", agent("--steps", 400, "--step-s", 2.0, "--drain"), ram_mb=200, cls="background", grace_s=10)
        self.drive(lambda: self.st.get(fast).state == "RUNNING" and self.st.get(slow).state == "RUNNING")
        time.sleep(0.3)
        ia = self.submit("ia", agent("--steps", 3, "--step-s", 0.05), ram_mb=200, cls="interactive", cpus=4)
        self.drive(lambda: self.st.get(ia).state in ("RUNNING", "COMPLETED"), timeout=30)
        starts = [d.get("attempt") for e, j, d in self.events("START") if j == fast]
        self.assertEqual(starts, [1], "the fast victim restarted before the job it was preempted for had started")
        self.assertEqual([d.get("held_for") for e, j, d in self.events("REQUEUE") if j == fast], [ia])
        self.drive(self.done(ia))
        self.drive(lambda: self.st.get(fast).state == "RUNNING" and self.st.get(fast).requeues == 1, timeout=30)

    def test_fence_expires(self):
        self.d.cfg.fence_max_s = 0.3
        bg = self.submit("bg", agent("--steps", 400, "--step-s", 0.05), ram_mb=200, cls="background", grace_s=5)
        self.drive(lambda: self.st.get(bg).state == "RUNNING")
        j = self.st.get(bg)
        self.d._fence[bg] = (999, time.time() + 0.3)
        self.assertTrue(self.d._fenced(j, time.time()) is False)      # beneficiary 999 does not exist: released at once
        self.assertNotIn(bg, self.d._fence)



if __name__ == "__main__":
    unittest.main()


class FakeAdapter:
    def __init__(self, fail=False):
        self.unloaded, self.fail = [], fail

    def unload(self, model):
        if self.fail:
            raise RuntimeError("server down")
        self.unloaded.append(model)


class AdapterTests(Harness):
    def _two_models(self):
        a = self.submit("a", agent("--steps", 1), model="m1", model_vram_mb=9000, vram_mb=1000)
        self.drive(self.done(a))
        # m1 is now idle-but-warm; m2 needs the space, so the ledger evicts m1
        b = self.submit("b", agent("--steps", 1), model="m2", model_vram_mb=5000, vram_mb=1000)
        self.drive(self.done(b))
        return a, b

    def test_ledger_eviction_unloads_model_in_server(self):
        self.d.adapter = FakeAdapter()
        self._two_models()
        self.assertEqual(self.d.adapter.unloaded, ["m1"])
        self.assertEqual([e for e, *_ in self.events("ADAPTER_UNLOAD")], ["ADAPTER_UNLOAD"])

    def test_adapter_failure_is_audited_not_fatal(self):
        self.d.adapter = FakeAdapter(fail=True)
        a, b = self._two_models()
        self.assertEqual(self.st.get(b).state, "COMPLETED")
        self.assertEqual(len(self.events("ADAPTER_ERROR")), 1)

    def test_no_adapter_means_no_calls(self):
        self._two_models()
        self.assertEqual(self.events("ADAPTER_UNLOAD"), [])


class ReconcilingAdapter(FakeAdapter):
    """Fake model server that can also report what it has loaded."""

    def __init__(self):
        super().__init__()
        self.loaded = {}

    def loaded_mb(self):
        return dict(self.loaded)

    def unload(self, model):
        super().unload(model)
        self.loaded.pop(model, None)


class ReconcileTests(Harness):
    def setUp(self):
        super().setUp()
        self.ad = ReconcilingAdapter()
        self.d.adapter = self.ad
        self.d.cfg.reconcile_every_s = 0          # reconcile on every tick

    def models(self):
        return {m["name"]: m for m in self.d.ledger.snapshot()["gpus"][0]["models"]}

    def test_foreign_model_is_adopted_then_evicted_when_a_job_needs_the_space(self):
        self.ad.loaded["someone-elses:7b"] = 9000                # loaded outside lsched
        self.drive(lambda: "someone-elses:7b" in self.models())
        self.assertTrue(self.models()["someone-elses:7b"]["foreign"])
        self.assertEqual(len(self.events("LEDGER_ADOPT")), 1)
        j = self.submit("needs-space", agent("--steps", 1), model="m8", model_vram_mb=5000, vram_mb=1000)
        self.drive(self.done(j))
        self.assertEqual(self.st.get(j).state, "COMPLETED")
        self.assertEqual(self.ad.unloaded, ["someone-elses:7b"])  # server really asked to free it
        self.assertNotIn("someone-elses:7b", self.models())

    def test_job_reusing_a_foreign_model_starts_warm_and_takes_ownership(self):
        self.ad.loaded["m8"] = 5000                              # user loaded it by hand
        self.drive(lambda: "m8" in self.models())
        self.assertTrue(self.models()["m8"]["foreign"])
        j = self.submit("uses-it", agent("--steps", 10, "--step-s", 0.2), model="m8",
                        model_vram_mb=5000, vram_mb=1000)
        self.drive(lambda: j in self.d.live)
        start = [d for _, jid, d in self.events("START") if jid == j][0]
        self.assertTrue(start["model_warm"])                     # no cold load needed
        self.assertFalse(self.models()["m8"]["foreign"])         # now managed (TTL applies later)
        self.assertEqual(len(self.events("LEDGER_ADOPT")), 1)    # adopted once, not duplicated
        self.drive(self.done(j))

    def test_model_that_vanishes_from_server_is_dropped_from_ledger(self):
        j = self.submit("a", agent("--steps", 1), model="m8", model_vram_mb=5000, vram_mb=1000)
        self.ad.loaded["m8"] = 5000                              # the job "loaded" it
        self.drive(self.done(j))
        self.drive(lambda: "m8" in self.models())                # idle but warm: server agrees
        self.ad.loaded.pop("m8")                                 # server evicts it on its own
        self.drive(lambda: "m8" not in self.models())
        self.assertEqual([d["model"] for _, _, d in self.events("LEDGER_GONE")], ["m8"])

    def test_wrong_declared_size_is_corrected_while_running(self):
        j = self.submit("liar", agent("--steps", 15, "--step-s", 0.2), model="m8",
                        model_vram_mb=1000, vram_mb=100)
        self.drive(lambda: j in self.d.live)                     # job started; model not loaded yet
        self.ad.loaded["m8"] = 4000                              # server then loads it: 4x the declaration
        self.drive(lambda: self.models().get("m8", {}).get("mb") == 4000)
        ev = self.events("LEDGER_RESIZE")[0][2]
        self.assertEqual((ev["declared_mb"], ev["server_mb"]), (1000, 4000))
        self.drive(self.done(j))

    def test_overcommit_is_reported_once_not_every_tick(self):
        self.ad.loaded.update({"a": 9000, "b": 6000})            # 15000 > 12000
        self.drive(lambda: len(self.events("LEDGER_OVERCOMMIT")) >= 1)
        for _ in range(8):
            self.d.tick()
            time.sleep(0.05)
        self.assertEqual(len(self.events("LEDGER_OVERCOMMIT")), 1)

    def test_reconcile_off_without_support_or_when_disabled(self):
        self.d.cfg.reconcile_every_s = None
        self.ad.loaded["x"] = 100
        for _ in range(5):
            self.d.tick()
        self.assertEqual(self.events("LEDGER_ADOPT"), [])


class SpillAdapter(ReconcilingAdapter):
    def __init__(self):
        super().__init__()
        self.spill = {}

    def partial_offload(self):
        return dict(self.spill)


class PartialOffloadTests(Harness):
    def test_cpu_spill_is_reported_once_per_change_and_clears(self):
        ad = SpillAdapter()
        self.d.adapter = ad
        self.d.cfg.reconcile_every_s = 0
        ad.spill = {"big:14b": 62}
        for _ in range(6):
            self.d.tick()
        ev = self.events("MODEL_PARTIAL_OFFLOAD")
        self.assertEqual([(d["model"], d["percent_on_gpu"]) for _, _, d in ev], [("big:14b", 62)])
        ad.spill = {"big:14b": 40}                       # got worse -> reported again
        self.d.tick()
        self.assertEqual(len(self.events("MODEL_PARTIAL_OFFLOAD")), 2)
        ad.spill = {}                                    # fixed -> forgotten
        self.d.tick()
        ad.spill = {"big:14b": 40}                       # regresses to a previously-seen value
        self.d.tick()
        self.assertEqual(len(self.events("MODEL_PARTIAL_OFFLOAD")), 3)
