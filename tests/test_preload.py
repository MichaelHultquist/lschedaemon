"""Start-up preload: models loaded before any job asks for them, pinned in the ledger (no idle TTL, evicted last)."""
import json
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
from lsched.adapters.ollama import OllamaAdapter
from lsched.daemon import Daemon
from lsched.inventory import from_sim
from lsched.ledger import Ledger
from lsched.policy import Config
from lsched.spec import JobSpec


def ledger():
    return Ledger(from_sim("cpus=4,ram=16000,vram=16384"), 150)


class LedgerPreloadTests(unittest.TestCase):
    def test_reserve_idle_makes_an_idle_pinned_resident(self):
        L = ledger()
        self.assertEqual(L.reserve_idle("big", 9000, 0.0), (True, ""))
        self.assertTrue(L.resident("big"))
        self.assertEqual(L.models[0]["big"]["refs"], 0)
        self.assertEqual(L.allocs, {})                                   # no phantom job left behind
        self.assertEqual(L.reserve_idle("big", 9000, 1.0), (True, "already resident"))

    def test_it_never_evicts_to_make_room(self):
        L = ledger()
        L.reserve_idle("a", 9000, 0.0)
        ok, why = L.reserve_idle("b", 9000, 1.0)
        self.assertFalse(ok)
        self.assertIn("would have to evict a", why)
        self.assertTrue(L.resident("a"))
        self.assertFalse(L.resident("b"))

    def test_a_directed_conflict_decides_which_order_may_be_preloaded(self):
        L = ledger()
        L.add_conflict("small", "big", newcomer="big")                   # an idle small is dropped when big comes after
        self.assertTrue(L.reserve_idle("small", 4500, 0.0)[0])
        ok, why = L.reserve_idle("big", 9000, 1.0)
        self.assertFalse(ok)
        self.assertIn("evict small", why)
        L2 = ledger()
        L2.add_conflict("small", "big", newcomer="big")
        self.assertTrue(L2.reserve_idle("big", 9000, 0.0)[0])
        self.assertTrue(L2.reserve_idle("small", 4500, 1.0)[0])          # the harmless order

    def test_pinned_models_do_not_expire_but_others_do(self):
        L = ledger()
        L.reserve_idle("pinned", 4000, 0.0)
        L.commit(1, JobSpec(name="j", command=["true"], model="other", model_vram_mb=3000, ram_mb=1),
                 L.plan(JobSpec(name="j", command=["true"], model="other", model_vram_mb=3000, ram_mb=1)), 0.0)
        L.release(1, 0.0)
        gone = L.expire_models(1000.0, 30.0)
        self.assertEqual(gone, [(0, "other")])
        self.assertTrue(L.resident("pinned"))

    def test_eviction_takes_an_unpinned_model_first(self):
        L = ledger()
        L.reserve_idle("old_pinned", 6000, 0.0)                          # staler, so plain LRU would pick it
        spec_b = JobSpec(name="b", command=["true"], model="b", model_vram_mb=6000, ram_mb=1)
        L.commit(1, spec_b, L.plan(spec_b), 5.0)
        L.release(1, 5.0)
        need = JobSpec(name="c", command=["true"], model="c", model_vram_mb=6000, ram_mb=1)
        pl = L.plan(need)
        self.assertEqual([n for _, n in pl.evict], ["b"])
        # ... but a pinned model does go when nothing else is enough
        big = JobSpec(name="d", command=["true"], model="d", model_vram_mb=12000, ram_mb=1)
        self.assertEqual(sorted(n for _, n in L.plan(big).evict), ["b", "old_pinned"])

    def test_a_model_still_loading_is_not_dropped_by_reconcile(self):
        L = ledger()
        L.reserve_idle("big", 9000, 0.0, loading_for=300.0)
        self.assertEqual(L.reconcile({}, 5.0), [])                       # the server does not list it yet
        self.assertTrue(L.resident("big"))
        L.loaded("big")                                                  # load finished
        self.assertEqual([e[0] for e in L.reconcile({}, 6.0)], ["GONE"])  # now an absence means something


class DaemonPreloadTests(unittest.TestCase):
    def setUp(self):
        self.srv, self.url = fake_ollama.start(models={"big": 9000, "small": 4500}, capacity_mb=16384,
                                               newcomer_limit_mb=13000)
        self.tmp = tempfile.TemporaryDirectory()
        home = Path(self.tmp.name)
        from_sim("cpus=4,ram=16000,vram=16384").save(home / "inventory.json")
        self.ad = OllamaAdapter(self.url)
        self.d = Daemon(home, Config(tick_s=0.05, model_ttl_s=0.2, model_overhead_mb=150, reconcile_every_s=0.1),
                        adapter=self.ad)

    def tearDown(self):
        self.srv.shutdown()
        self.tmp.cleanup()

    def events(self, name):
        return [json.loads(r["detail"]) for r in self.d.store.audit_rows() if r["event"] == name]

    def test_preload_loads_in_order_and_audits(self):
        got = self.d.preload([("big", 9000), ("small", 4500)], num_ctx=2048, wait=True)
        self.assertEqual(got, [("big", "loaded"), ("small", "loaded")])
        self.assertEqual(sorted(self.ad.loaded_mb()), ["big", "small"])
        self.assertEqual([e["model"] for e in self.events("MODEL_PRELOAD")], ["big", "small"])
        self.assertEqual(self.events("PRELOAD_FAILED"), [])

    def test_preloaded_models_survive_the_idle_ttl_and_reconcile(self):
        self.d.preload([("big", 9000), ("small", 4500)], num_ctx=2048, wait=True)
        end = time.time() + 1.0                                          # 5x the 0.2 s TTL, many reconciles
        while time.time() < end:
            self.d.tick()
            time.sleep(0.05)
        self.assertTrue(self.d.ledger.resident("big") and self.d.ledger.resident("small"))
        self.assertEqual(sorted(self.ad.loaded_mb()), ["big", "small"])
        self.assertEqual(self.events("MODEL_EXPIRE"), [])

    def test_a_job_on_a_preloaded_model_starts_warm(self):
        self.d.preload([("big", 9000)], num_ctx=2048, wait=True)
        jid = self.d.store.submit(JobSpec(name="chat", command=["true"], cls="interactive", model="big",
                                          model_vram_mb=9000, ram_mb=10, max_wall_s=30))
        end = time.time() + 10
        while time.time() < end and self.d.store.get(jid).state not in ("COMPLETED", "FAILED"):
            self.d.tick()
            time.sleep(0.05)
        self.assertEqual(self.d.store.get(jid).state, "COMPLETED")
        starts = [json.loads(r["detail"]) for r in self.d.store.audit_rows() if r["event"] == "START"]
        self.assertTrue(starts[0]["model_warm"])

    def test_the_harmful_order_is_skipped_with_a_reason(self):
        self.d.set_conflicts([("small", "big", "big")])                  # loading big after small drops small
        got = self.d.preload([("small", 4500), ("big", 9000)], num_ctx=2048, wait=True)
        self.assertEqual(got[0], ("small", "loaded"))
        self.assertTrue(got[1][1].startswith("skipped: would have to evict small"), got)
        self.assertEqual(self.events("PRELOAD_SKIPPED")[0]["model"], "big")
        self.assertEqual(list(self.ad.loaded_mb()), ["small"])           # and the server was never asked to load it

    def test_a_failed_load_leaves_no_ledger_entry(self):
        got = self.d.preload([("nope", 1000), ("big", 9000)], num_ctx=2048, wait=True)
        self.assertTrue(got[0][1].startswith("failed"))
        self.assertEqual(got[1], ("big", "loaded"))                      # the next model still loads
        self.assertFalse(self.d.ledger.resident("nope"))
        self.assertEqual(self.events("PRELOAD_FAILED")[0]["model"], "nope")

    def test_without_an_adapter_it_refuses(self):
        h2 = Path(self.tmp.name) / "h2"
        h2.mkdir()
        from_sim("cpus=4,ram=16000,vram=16384").save(h2 / "inventory.json")
        d = Daemon(h2, Config(), adapter=None)
        with self.assertRaises(RuntimeError):
            d.preload([("big", 9000)])

    def test_background_mode_returns_a_thread(self):
        th = self.d.preload([("big", 9000)], num_ctx=2048)
        th.join(10)
        self.assertFalse(th.is_alive())
        self.assertTrue(self.d.ledger.resident("big"))


class CliPreloadTests(unittest.TestCase):
    def test_run_reports_the_preload_order(self):
        srv, url = fake_ollama.start(models={"big": 9000, "small": 4500}, capacity_mb=16384)
        try:
            with tempfile.TemporaryDirectory() as t:
                home = Path(t) / "h"
                env = {"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}
                run = lambda *a: subprocess.run([sys.executable, "-m", "lsched", "--home", str(home), *a],
                                                capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=60)
                self.assertEqual(run("init", "--sim", "cpus=4,ram=16000,vram=16384").returncode, 0)
                r = run("run", "--ollama", url, "--preload", "big=9000", "small", "--exit-when-idle", "1")
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("preloading, in this order: big (9000 MB), small (size from the server)", r.stdout)
                r = run("run", "--preload", "big=9000", "--exit-when-idle", "1")
                self.assertNotEqual(r.returncode, 0)                     # needs --ollama
                self.assertIn("--preload needs --ollama", r.stdout + r.stderr)
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
