"""v17.7: unloading a model does not hold the daemon lock; a model being unloaded is not 'adopted' back."""
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_proxy import ProxyBase  # noqa: E402


class UnloadOffLockTests(ProxyBase):
    def events(self, name):
        import json
        return [(r["event"], r["job_id"], json.loads(r["detail"])) for r in self.d.store.audit_rows() if r["event"] == name]

    def slow_unload(self, secs):
        real = self.d.adapter.unload

        def slow(model):
            time.sleep(secs)
            return real(model)
        self.d.adapter.unload = slow

    def test_a_slow_unload_does_not_stall_other_requests(self):
        self.post("mid:7b", "background", n=3)                       # resident, idle
        self.slow_unload(2.0)
        self.spawn("chat", "big:14b", "interactive", n=3)            # must evict mid: a 2 s unload
        time.sleep(0.5)
        t0 = time.time()
        r = self.post("tiny:1b", "service", n=2)                     # fits beside everything: must not wait for it
        self.assertLess(r["end"] - t0, 1.0)
        self.assertNotIn("chat", self.results)                       # the chat request is still waiting for the unload
        self.join()
        self.assertEqual(self.results["chat"]["status"], 200)
        self.assertGreater(self.results["chat"]["wait"], -1)

    def test_the_unload_is_audited_with_its_duration(self):
        self.post("mid:7b", "background", n=3)
        self.slow_unload(0.6)
        self.post("big:14b", "interactive", n=3)
        rows = [d for e, _, d in self.events("ADAPTER_UNLOAD") if d["model"] == "mid:7b"]
        self.assertEqual(len(rows), 1)
        self.assertGreaterEqual(rows[0]["took_s"], 0.5)
        ok, bad = self.d.store.verify_audit()
        self.assertTrue(ok, bad)

    def test_a_model_just_unloaded_is_not_adopted_back_while_the_server_still_lists_it(self):
        self.post("mid:7b", "background", n=3)
        self.post("big:14b", "interactive", n=3)                     # evicts mid; its unload is settled by now
        n_before = len(self.events("LEDGER_ADOPT"))
        self.d._reconcile(time.time(), ({"mid:7b": 4500, "big:14b": 9000}, {}))   # the server still lists mid
        self.assertEqual(len(self.events("LEDGER_ADOPT")), n_before)
        self.d._unl_grace.clear()
        self.d._reconcile(time.time(), ({"mid:7b": 4500, "big:14b": 9000}, {}))   # once the grace is over it is real
        self.assertEqual(len(self.events("LEDGER_ADOPT")), n_before + 1)

    def test_the_evicting_request_waits_until_the_server_has_really_dropped_the_model(self):
        self.post("mid:7b", "background", n=3)
        listed = {"n": 0}
        real = self.d.adapter.loaded_mb

        def lingering():
            out = dict(real())
            if listed["n"] < 4:                                  # the server keeps listing it for a while after the unload
                listed["n"] += 1
                out["mid:7b"] = 4500
            return out
        self.d.adapter.loaded_mb = lingering
        r = self.post("big:14b", "interactive", n=3)
        self.assertGreaterEqual(listed["n"], 4)
        rows = [d for e, _, d in self.events("ADAPTER_UNLOAD") if d["model"] == "mid:7b"]
        self.assertGreaterEqual(rows[0]["took_s"], 0.7)
        self.assertEqual(r["status"], 200)

    def test_a_server_that_cannot_be_asked_is_not_audited_on_every_tick(self):
        def boom():
            raise OSError("/api/ps: timed out")
        self.d.cfg.reconcile_every_s = 0.1
        self.d.adapter.loaded_mb = boom
        for _ in range(5):
            self.d._last_reconcile = 0
            self.d._reconcile_fetch(time.time())
        self.assertEqual(len(self.events("ADAPTER_ERROR")), 1)


if __name__ == "__main__":
    unittest.main()
