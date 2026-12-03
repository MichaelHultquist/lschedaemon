"""Calibration, run-time learning, anti-thrash, outside-VRAM watch, config file and single-instance lock."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fake_ollama
from lsched import calibration
from lsched.adapters.ollama import OllamaAdapter
from lsched.daemon import Daemon
from lsched.inventory import from_sim
from lsched.policy import Config
from lsched.spec import JobSpec

AGENT = str(ROOT / "examples" / "sim_agent.py")
ENV = {**os.environ, "PYTHONPATH": str(ROOT)}


def agent(*args):
    return [sys.executable, AGENT, *map(str, args)]


def lsched(home, *args, **kw):
    return subprocess.run([sys.executable, "-m", "lsched", "--home", str(home), *map(str, args)], capture_output=True,
                          text=True, env=ENV, cwd=str(ROOT), timeout=kw.pop("timeout", 60), **kw)


class CalibrationTests(unittest.TestCase):
    SIZES = {"big": 9000, "small": 4500}

    def setUp(self):
        self.srv, self.url = fake_ollama.start(models=self.SIZES, capacity_mb=16384, newcomer_limit_mb=13000)
        self.ad = OllamaAdapter(self.url)
        self.inv = from_sim("cpus=4,ram=16000,vram=16384")

    def tearDown(self):
        self.srv.shutdown()

    class Lagging:
        """A server whose /api/ps lists the model only after `lag` polls (or never)."""
        def __init__(self, lag, name="m:latest"):
            self.lag, self.name, self.polls = lag, name, 0

        def unload(self, m): pass
        def ps(self):
            if self.polls < 0:
                return []
            self.polls += 1
            return [] if self.polls <= self.lag else [{"name": self.name, "size_vram": 5 * 1048576 * 100}]
        def load(self, m, n, timeout=0):
            self.polls = 0
            return {"done": True, "done_reason": "load"}

    def test_a_listing_that_lags_the_load_is_waited_for(self):
        ad = self.Lagging(lag=4)
        self.assertEqual(calibration.measure_sizes(ad, ["m"], 2048, settle=0, wait_s=10), {"m": 500})

    def test_a_model_that_never_appears_is_reported_with_what_the_server_does_list(self):
        ad = self.Lagging(lag=10 ** 9, name="other:latest")
        ad.ps = lambda: [{"name": "other:latest", "size_vram": 1}]
        with self.assertRaises(RuntimeError) as cm:
            calibration.measure_sizes(ad, ["m"], 2048, settle=0, wait_s=1)
        self.assertIn("other:latest", str(cm.exception))
        self.assertIn("done_reason", str(cm.exception))

    def test_sizes_and_the_order_dependent_pair_are_found_and_saved(self):
        cal = calibration.calibrate(self.ad, self.inv, ["big", "small"], 2048, 150, both_orders=True, settle=0, say=lambda *_: None)
        self.assertEqual(cal["sizes"], self.SIZES)
        # only one order breaks: loading big while small is resident. The reverse order is allowed (directed).
        self.assertEqual(calibration.conflict_pairs(cal), [("big", "small", "big")])
        self.assertEqual(len(cal["conflicts"]), 1)
        self.assertEqual(cal["conflicts"][0]["first"], "small")
        self.assertEqual(cal["conflicts"][0]["second"], "big")
        self.assertTrue(cal["conflicts"][0]["directed"])
        self.assertTrue(any("other order is allowed" in ln for ln in cal["report"]))
        with tempfile.TemporaryDirectory() as d:
            calibration.save(d, cal)
            self.assertEqual(calibration.load(d)["sizes"], self.SIZES)
            self.assertIsNone(calibration.load(d + "/nowhere"))

    def test_one_order_misses_it(self):
        cal = calibration.calibrate(self.ad, self.inv, ["big", "small"], 2048, 150, both_orders=False, settle=0, say=lambda *_: None)
        self.assertEqual(cal["conflicts"], [])

    def test_a_version_1_file_is_read_as_symmetric(self):
        old = {"conflicts": [{"a": "big", "b": "small", "first": "small", "evicted": "small"}]}
        self.assertEqual(calibration.conflict_pairs(old), [("big", "small")])

    def test_staleness(self):
        cal = calibration.calibrate(self.ad, self.inv, ["big", "small"], 2048, 150, settle=0, say=lambda *_: None)
        same = calibration.fingerprint(self.ad, self.inv, ["big", "small"], 2048)
        self.assertEqual(calibration.stale_reasons(cal, same), [])
        newer = json.loads(json.dumps(same))
        newer["ollama"] = "9.9"
        newer["gpus"] = [["other", 8000]]
        newer["digests"] = {"big:latest": "abc"}
        cal["fingerprint"]["digests"] = {"big:latest": "xyz"}
        why = " | ".join(calibration.stale_reasons(cal, newer))
        self.assertIn("server version", why)
        self.assertIn("GPU changed", why)
        self.assertIn("model big:latest changed", why)

    def test_learned_conflicts_are_dropped_by_a_fresh_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            calibration.save_learned(d, [("a", "b", 1.0)])
            self.assertEqual(calibration.load_learned(d), [("a", "b")])
            calibration.save(d, {"conflicts": []})
            self.assertEqual(calibration.load_learned(d), [])


class LearningTests(unittest.TestCase):
    """The server drops an idle model soon after another was loaded: remember the pair."""

    class Server:
        def __init__(self, loaded):
            self.loaded = loaded

        def loaded_mb(self):
            return dict(self.loaded)

        def unload(self, m):
            pass

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        from_sim("cpus=4,ram=16000,vram=16384").save(self.home / "inventory.json")
        self.T = [1000.0]
        self.srv = self.Server({})
        self.d = Daemon(self.home, Config(reconcile_every_s=1.0, model_ttl_s=600, learn_conflicts=True), clock=lambda: self.T[0], adapter=self.srv)

    def tearDown(self):
        self.d.shutdown()
        self.tmp.cleanup()

    def use(self, jid, model, mb, at, release_at):
        spec = JobSpec(name=model, command=["true"], model=model, model_vram_mb=mb, ram_mb=1)
        self.d.ledger.commit(jid, spec, self.d.ledger.plan(spec), at)
        self.d._load_ts[self.d.ledger._n(model)] = at
        self.d.ledger.release(jid, release_at)

    def events(self, name):
        return [json.loads(r["detail"]) for r in self.d.store.audit_rows() if r["event"] == name]

    def test_a_pair_is_learned_persisted_and_reloaded(self):
        self.use(1, "a:latest", 4500, 1000.0, 1002.0)
        self.use(2, "b:latest", 9000, 1005.0, 1006.0)
        self.srv.loaded = {"b:latest": 9000}                 # the server evicted the idle a
        self.T[0] = 1010.0
        self.d._reconcile(1010.0)
        self.assertIn(frozenset(("a:latest", "b:latest")), self.d.ledger.conflicts)
        self.assertEqual(self.events("CONFLICT_LEARNED")[0]["models"], ["a:latest", "b:latest"])
        d2 = Daemon(self.home, Config(), adapter=self.srv)
        try:
            self.assertIn(frozenset(("a:latest", "b:latest")), d2.ledger.conflicts)
        finally:
            d2.shutdown()

    def test_two_possible_culprits_are_only_reported(self):
        self.use(1, "a:latest", 3000, 1000.0, 1002.0)
        self.use(2, "b:latest", 3000, 1005.0, 1006.0)
        self.use(3, "c:latest", 3000, 1006.0, 1007.0)
        self.srv.loaded = {"b:latest": 3000, "c:latest": 3000}
        self.d._reconcile(1010.0)
        self.assertEqual(self.d.ledger.conflicts, set())
        self.assertEqual(len(self.events("EVICTION_SUSPECTED")), 1)

    def test_a_model_that_was_idle_for_long_is_not_blamed_on_a_newcomer(self):
        self.use(1, "a:latest", 4500, 100.0, 120.0)
        self.use(2, "b:latest", 9000, 990.0, 995.0)
        self.srv.loaded = {"b:latest": 9000}
        self.d._reconcile(1010.0)                              # a idle for 890 s: its keep-alive ran out
        self.assertEqual(self.d.ledger.conflicts, set())
        self.assertEqual(self.events("CONFLICT_LEARNED"), [])

    def test_learning_is_off_by_default_and_the_event_is_only_audited(self):
        self.assertFalse(Config().learn_conflicts)
        self.d.cfg.learn_conflicts = False
        self.use(1, "a:latest", 4500, 1000.0, 1002.0)
        self.use(2, "b:latest", 9000, 1005.0, 1006.0)
        self.srv.loaded = {"b:latest": 9000}
        self.d._reconcile(1010.0)
        self.assertEqual(self.d.ledger.conflicts, set())
        self.assertEqual(self.events("EVICTION_SUSPECTED")[0]["candidates"], ["b:latest"])      # reported, not acted on


class ServerOutageTests(LearningTests):
    """A server that was down and comes back empty has not evicted anything: it restarted."""

    class Flaky(LearningTests.Server):
        down = False

        def loaded_mb(self):
            if self.down:
                raise OSError("Connection refused")
            return dict(self.loaded)

    def setUp(self):
        self.Server = self.Flaky
        super().setUp()

    def test_models_missing_after_an_outage_are_a_restart_not_an_eviction(self):
        self.use(1, "a:latest", 4500, 1000.0, 1002.0)
        self.use(2, "b:latest", 3000, 1003.0, 1004.0)
        self.srv.loaded = {"a:latest": 4500, "b:latest": 3000}
        self.d._reconcile(1005.0)
        self.srv.down = True
        self.T[0] = 1010.0
        self.d._reconcile(1010.0)                                # fails: counted, nothing else happens
        self.d._last_reconcile = float("-inf")
        self.d._reconcile(1011.0)
        self.assertEqual(self.d._ps_errors, 2)
        self.srv.down = False
        self.srv.loaded = {}                                     # it came back with nothing loaded
        self.d._last_reconcile = float("-inf")
        self.d._reconcile(1012.0)
        self.assertEqual(self.events("EVICTION_SUSPECTED"), [])
        self.assertEqual(self.d.ledger.conflicts, set())
        r = self.events("MODEL_SERVER_RESTARTED")
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["models_gone"], ["a:latest", "b:latest"])

    def test_an_eviction_without_an_outage_is_still_reported(self):
        self.use(1, "a:latest", 3000, 1000.0, 1002.0)
        self.use(2, "b:latest", 3000, 1005.0, 1006.0)
        self.use(3, "c:latest", 3000, 1006.0, 1007.0)
        self.srv.loaded = {"b:latest": 3000, "c:latest": 3000}
        self.d._reconcile(1010.0)
        self.assertEqual(len(self.events("EVICTION_SUSPECTED")), 1)
        self.assertEqual(self.events("MODEL_SERVER_RESTARTED"), [])

    def test_health_turns_unhealthy_after_two_failed_polls(self):
        self.assertTrue(self.d.health()["ok"])
        self.srv.down = True
        self.d._last_reconcile = float("-inf")
        self.d._reconcile(1010.0)
        self.assertTrue(self.d.health()["ok"])                   # one failed poll can be a timeout
        self.d._last_reconcile = float("-inf")
        self.d._reconcile(1011.0)
        self.assertFalse(self.d.health()["ok"])
        self.srv.down = False
        self.d._last_reconcile = float("-inf")
        self.d._reconcile(1012.0)
        self.assertTrue(self.d.health()["ok"])


class ExternalVramTests(unittest.TestCase):
    def test_other_programs_memory_is_taken_off_the_card_and_given_back(self):
        with tempfile.TemporaryDirectory() as t:
            home = Path(t)
            from_sim("cpus=4,ram=16000,vram=16384").save(home / "inventory.json")
            srv = LearningTests.Server({"a:latest": 3000})
            d = Daemon(home, Config(reconcile_every_s=0.0, watch_external_vram=True), adapter=srv)
            try:
                used = [5000]
                d.vram_probe = lambda gi: used[0]
                for _ in range(3):
                    d._reconcile(time.time())
                self.assertEqual(d.ledger.external[0], 2000)
                spec = JobSpec(name="big", command=["true"], model="big", model_vram_mb=15000, ram_mb=1)
                d.ledger.models[0].pop("a:latest", None)
                self.assertIsNone(d.ledger.plan(spec))               # 15000 + 2000 external > 16384: refused
                used[0] = 3100                                      # the other program left (noise is ignored)
                for _ in range(3):
                    d._reconcile(time.time())
                self.assertEqual(d.ledger.external[0], 0)
                d.ledger.models[0].pop("a:latest", None)
                self.assertIsNotNone(d.ledger.plan(spec))
                self.assertTrue([r for r in d.store.audit_rows() if r["event"] == "EXTERNAL_VRAM"])
            finally:
                d.shutdown()

    def test_off_by_default(self):
        with tempfile.TemporaryDirectory() as t:
            home = Path(t)
            from_sim("cpus=4,ram=16000,vram=16384").save(home / "inventory.json")
            d = Daemon(home, Config(reconcile_every_s=0.0), adapter=LearningTests.Server({}))
            try:
                d.vram_probe = lambda gi: 9000
                for _ in range(4):
                    d._reconcile(time.time())
                self.assertEqual(d.ledger.external[0], 0)
            finally:
                d.shutdown()


class AntiThrashTests(unittest.TestCase):
    """12 GB card: an 8 GB background model and an 8 GB interactive one cannot share it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        from_sim("cpus=4,ram=4000,vram=12000").save(self.home / "inventory.json")

    def tearDown(self):
        self.d.shutdown()
        self.tmp.cleanup()

    def make(self, **cfg):
        self.d = Daemon(self.home, Config(tick_s=0.1, model_ttl_s=60, **cfg))
        self.st = self.d.store

    def drive(self, cond, timeout=40.0):
        end = time.time() + timeout
        while time.time() < end:
            self.d.tick()
            if cond():
                return True
            time.sleep(0.1)
        return False

    def events(self, name):
        return [(r["job_id"], json.loads(r["detail"])) for r in self.st.audit_rows() if r["event"] == name]

    def bg(self, steps=60):
        return self.st.submit(JobSpec(name="bg", command=agent("--steps", steps, "--step-s", 0.1, "--load-s", 0.1, "--ckpt-every", 5),
                                      cls="background", model="m-bg", model_vram_mb=8000, vram_mb=100, max_requeues=10))

    def ia(self, name="ia"):
        return self.st.submit(JobSpec(name=name, command=agent("--steps", 5, "--step-s", 0.1, "--load-s", 0.1), cls="interactive",
                                      model="m-ia", model_vram_mb=8000, vram_mb=100))

    def test_default_preempts_at_once(self):
        self.make()
        bg = self.bg()
        self.assertTrue(self.drive(lambda: self.st.get(bg).progress >= 0.1))
        self.ia()
        self.assertTrue(self.drive(lambda: self.events("PREEMPT"), 10))

    def test_min_run_time_delays_the_preemption(self):
        self.make(min_run_s=3.0)
        bg = self.bg()
        self.assertTrue(self.drive(lambda: self.st.get(bg).progress >= 0.1))
        t0 = time.time()
        self.ia()
        self.assertFalse(self.drive(lambda: self.events("PREEMPT"), 1.0))      # too young to be a victim
        self.assertTrue(self.drive(lambda: self.events("PREEMPT"), 10))
        self.assertGreaterEqual(time.time() - t0, 1.5)

    def test_a_job_preempted_often_enough_is_protected(self):
        self.make(protect_after_preempts=1)
        bg = self.bg(steps=40)
        self.assertTrue(self.drive(lambda: self.st.get(bg).progress >= 0.1))
        self.ia("ia1")
        self.assertTrue(self.drive(lambda: self.st.get(bg).requeues >= 1, 15))   # pushed aside once
        self.assertTrue(self.drive(lambda: self.st.get(bg).state == "RUNNING", 15))
        ia2 = self.ia("ia2")
        self.assertTrue(self.drive(lambda: self.st.get(bg).state == "COMPLETED", 40))   # protected: it finished first
        self.assertEqual(len(self.events("PREEMPT")), 1)
        self.assertTrue(self.drive(lambda: self.st.get(ia2).state == "COMPLETED", 15))


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.srv, self.url = fake_ollama.start(models={"big": 9000, "small": 4500}, capacity_mb=16384, newcomer_limit_mb=13000)
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "h"
        self.assertEqual(lsched(self.home, "init", "--sim", "cpus=4,ram=16000,vram=16384").returncode, 0)

    def tearDown(self):
        self.srv.shutdown()
        self.tmp.cleanup()

    def test_calibrate_then_run_uses_the_result_and_serves_the_proxy(self):
        r = lsched(self.home, "calibrate", "--models", "big,small", "--num-ctx", "2048", "--ollama", self.url)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("1 conflicting pair", r.stdout)
        r = lsched(self.home, "run", "--ollama", self.url, "--proxy-port", "0", "--exit-when-idle", "1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("calibration loaded: 1 conflicting model pair(s)", r.stdout)
        self.assertIn("request proxy on http://127.0.0.1:", r.stdout)
        self.assertIn("model TTL 300s", r.stdout)                         # the proxy keeps models warm longer

    def test_a_stale_calibration_is_ignored(self):
        lsched(self.home, "calibrate", "--models", "big,small", "--num-ctx", "2048", "--ollama", self.url)
        p = self.home / "calibration.json"
        cal = json.loads(p.read_text())
        cal["fingerprint"]["gpus"] = [["old card", 8000]]
        p.write_text(json.dumps(cal))
        r = lsched(self.home, "run", "--ollama", self.url, "--exit-when-idle", "1")
        self.assertIn("calibration IGNORED (stale: GPU changed)", r.stdout)

    def test_calibrate_refuses_while_models_are_loaded_unless_forced(self):
        OllamaAdapter(self.url).load("big")
        r = lsched(self.home, "calibrate", "--models", "big,small", "--ollama", self.url)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--force", r.stdout + r.stderr)

    def test_without_a_calibration_run_says_so(self):
        r = lsched(self.home, "run", "--exit-when-idle", "1")
        self.assertIn("no calibration", r.stdout)

    def test_submit_takes_the_model_size_from_the_calibration(self):
        lsched(self.home, "calibrate", "--models", "big,small", "--num-ctx", "2048", "--ollama", self.url)
        r = lsched(self.home, "submit", "--name", "x", "--model", "big", "--", "true")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("model size 9000 MB from calibration", r.stderr)
        self.assertEqual(json.loads(lsched(self.home, "status", 1).stdout)["spec"]["model_vram_mb"], 9000)

    def test_a_second_daemon_for_the_same_state_directory_is_refused(self):
        p = subprocess.Popen([sys.executable, "-m", "lsched", "--home", str(self.home), "run", "--exit-when-idle", "60"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV, cwd=str(ROOT))
        try:
            end = time.time() + 10
            while not (self.home / "daemon.lock").exists() and time.time() < end:
                time.sleep(0.1)
            time.sleep(0.5)
            r = lsched(self.home, "run", "--exit-when-idle", "1")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("another lsched daemon already runs", r.stdout + r.stderr)
        finally:
            p.terminate()
            p.wait(10)

    def test_config_file_supplies_defaults_and_flags_override_it(self):
        cfg = Path(self.tmp.name) / "c.toml"
        cfg.write_text('[run]\nmodel_ttl = 77\n\n[classes]\n"my-chat-app" = "interactive"\n')
        r = lsched(self.home, "run", "--config", cfg, "--exit-when-idle", "1")
        self.assertIn("model TTL 77s", r.stdout)
        r = lsched(self.home, "run", "--config", cfg, "--model-ttl", "5", "--exit-when-idle", "1")
        self.assertIn("model TTL 5s", r.stdout)

    def test_config_file_mistakes_are_reported(self):
        cfg = Path(self.tmp.name) / "c.toml"
        cfg.write_text('[run]\nmodel_tll = 77\n')
        r = lsched(self.home, "run", "--config", cfg, "--exit-when-idle", "1")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unknown [run] option(s): model_tll", r.stdout + r.stderr)
        cfg.write_text('[classes]\n"x" = "vip"\n')
        r = lsched(self.home, "run", "--config", cfg, "--exit-when-idle", "1")
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
