"""v17.5: preloaded models get their keep_alive re-asserted, are reloaded when lost, and wasted preloads are visible."""
import json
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
from lsched.policy import Config
from lsched.spec import JobSpec


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.srv, self.url = fake_ollama.start(models={"big": 9000, "small": 4500, "other": 8000}, capacity_mb=16384,
                                               newcomer_limit_mb=13000)
        self.tmp = tempfile.TemporaryDirectory()
        home = Path(self.tmp.name)
        from_sim("cpus=4,ram=16000,vram=16384").save(home / "inventory.json")
        self.ad = OllamaAdapter(self.url)
        self.calls = []
        real = self.ad.load
        self.ad.load = lambda m, *a, **k: (self.calls.append((m, k.get("keep_alive"))), real(m, *a, **k))[1]
        self.d = Daemon(home, Config(tick_s=0.05, model_ttl_s=0.2, model_overhead_mb=150, reconcile_every_s=0.1,
                                     preload_refresh_s=3600), adapter=self.ad)

    def tearDown(self):
        self.srv.shutdown()
        self.tmp.cleanup()

    def events(self, name):
        return [json.loads(r["detail"]) for r in self.d.store.audit_rows() if r["event"] == name]

    def refresh(self):
        with self.d.lock:
            self.d._refresh_at = 0.0
            self.d._refresh_preloaded(time.time())
        th = self.d._refresh_thread
        if th is not None:
            th.join(10)

    def test_resident_models_get_keep_alive_reasserted(self):
        self.d.preload([("big", 9000)], num_ctx=2048, wait=True)
        self.calls.clear()
        self.refresh()
        self.assertEqual(self.calls, [("big", -1)])
        self.assertEqual(self.events("MODEL_PRELOAD")[-1].get("reload"), None)      # a plain refresh is not logged

    def test_a_refresh_is_audited_and_never_runs_for_a_model_the_ledger_no_longer_holds(self):
        self.d.preload([("big", 9000)], num_ctx=2048, wait=True)
        self.calls.clear()
        with self.d.lock:                                         # snapshot taken while resident ...
            self.d._refresh_at = 0.0
            self.d._refresh_preloaded(time.time())
            th = self.d._refresh_thread
            self.d.ledger._drop(0, "big")                         # ... then evicted before the thread runs
        th.join(10)
        self.assertEqual(self.calls, [])                          # no keep_alive request that could cancel the eviction
        self.assertEqual(self.events("PRELOAD_REFRESH"), [])
        self.d.preload([("big", 9000)], num_ctx=2048, wait=True)
        self.refresh()
        self.assertEqual(len(self.events("PRELOAD_REFRESH")), 1)

    def test_a_model_in_use_is_not_refreshed(self):
        self.d.preload([("big", 9000)], num_ctx=2048, wait=True)
        with self.d.lock:
            self.d.ledger.models[0]["big"]["refs"] = 1             # a job is running on it
        self.calls.clear()
        self.refresh()
        self.assertEqual(self.calls, [])
        with self.d.lock:
            self.d.ledger.models[0]["big"]["refs"] = 0
        self.refresh()
        self.assertEqual(self.calls, [("big", -1)])

    def test_refresh_is_throttled_and_can_be_switched_off(self):
        self.d.preload([("big", 9000)], num_ctx=2048, wait=True)
        self.calls.clear()
        with self.d.lock:
            self.d._refresh_at = 0.0
            self.d._refresh_preloaded(time.time())
            self.d._refresh_preloaded(time.time())                                   # not due again yet
        self.d._refresh_thread.join(10)
        self.assertEqual(len(self.calls), 1)
        self.d.cfg.preload_refresh_s = 0
        self.calls.clear()
        self.refresh()
        self.assertEqual(self.calls, [])

    def test_a_model_lost_from_the_server_is_reloaded_when_nothing_waits(self):
        self.d.preload([("big", 9000)], num_ctx=2048, wait=True)
        self.d._refresh_at = time.time() + 3600                                    # no automatic refresh during the ticks
        self.ad.unload("big")                                                        # e.g. a request's own keep_alive expired
        end = time.time() + 5
        while time.time() < end and self.d.ledger.resident("big"):
            self.d.tick()
            time.sleep(0.05)
        self.assertFalse(self.d.ledger.resident("big"))
        self.refresh()
        self.assertIn("big", self.ad.loaded_mb())
        self.assertTrue(self.d.ledger.resident("big"))
        self.assertTrue(self.events("MODEL_PRELOAD")[-1]["reload"])

    def test_a_lost_model_is_not_reloaded_while_a_job_is_queued(self):
        self.d.preload([("big", 9000)], num_ctx=2048, wait=True)
        self.d._refresh_at = time.time() + 3600                                    # no automatic refresh during the ticks
        self.ad.unload("big")
        end = time.time() + 5
        while time.time() < end and self.d.ledger.resident("big"):
            self.d.tick()
            time.sleep(0.05)
        self.d.store.submit(JobSpec(name="q", command=["sleep", "30"], cls="background", model="other",
                                    model_vram_mb=8000, ram_mb=10, cpus=64, max_wall_s=60))   # cannot start: needs 64 cores
        self.calls.clear()
        self.refresh()
        self.assertEqual(self.calls, [])
        self.assertNotIn("big", self.ad.loaded_mb())

    def test_evicting_a_preloaded_model_for_a_job_is_audited(self):
        self.d.preload([("big", 9000), ("small", 4500)], num_ctx=2048, wait=True)
        jid = self.d.store.submit(JobSpec(name="batch", command=["true"], cls="background", model="other",
                                          model_vram_mb=8000, ram_mb=10, max_wall_s=30))
        end = time.time() + 10
        while time.time() < end and self.d.store.get(jid).state not in ("COMPLETED", "FAILED"):
            self.d.tick()
            time.sleep(0.05)
        ev = self.events("PRELOAD_EVICTED")
        self.assertTrue(ev)
        self.assertTrue(ev[0]["by"].startswith("job "))

    def test_preload_warns_when_a_queued_job_would_evict_it(self):
        self.d.store.submit(JobSpec(name="queued", command=["true"], cls="background", model="other",
                                    model_vram_mb=12000, ram_mb=10, max_wall_s=30))
        got = self.d.preload([("big", 9000)], num_ctx=2048, wait=True)
        self.assertTrue(got[0][1].startswith("warning:"), got)
        w = self.events("PRELOAD_WARNING")
        self.assertEqual(len(w), 1)
        self.assertEqual(w[0]["model"], "big")
        self.assertIn("big", self.ad.loaded_mb())                                      # a warning, not a refusal

    def test_no_warning_when_the_queued_job_fits_beside_it(self):
        self.d.store.submit(JobSpec(name="queued", command=["true"], cls="background", model="small",
                                    model_vram_mb=4500, ram_mb=10, max_wall_s=30))
        got = self.d.preload([("big", 9000)], num_ctx=2048, wait=True)
        self.assertEqual(got, [("big", "loaded")])
        self.assertEqual(self.events("PRELOAD_WARNING"), [])


if __name__ == "__main__":
    unittest.main()
