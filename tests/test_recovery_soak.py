"""v17.7: restart recovery, and a short soak (the long one is `python3 tests/soak.py 600`)."""
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fake_ollama  # noqa: E402
import soak  # noqa: E402
from lsched.adapters.ollama import OllamaAdapter  # noqa: E402
from lsched.daemon import Daemon  # noqa: E402
from lsched.inventory import from_sim  # noqa: E402
from lsched.policy import Config  # noqa: E402
from lsched.spec import JobSpec, PENDING  # noqa: E402


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        from_sim("cpus=4,ram=4000,vram=16384").save(self.home / "inventory.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_job_whose_daemon_died_is_requeued_and_its_orphan_process_killed(self):
        d1 = Daemon(self.home, Config(tick_s=0.1))
        jid = d1.store.submit(JobSpec(name="j", command=["sleep", "60"], cpus=1, ram_mb=100, max_wall_s=100))
        orphan = subprocess.Popen(["sleep", "60"], start_new_session=True)       # the job's process group
        d1.store.update(jid, state="RUNNING", pid=orphan.pid, start_ts=time.time())
        d1.store.conn.close()
        d2 = Daemon(self.home, Config(tick_s=0.1))                                 # the restart
        job = d2.store.get(jid)
        self.assertEqual(job.state, PENDING)
        self.assertEqual(job.requeues, 1)
        for _ in range(50):                                                        # the orphan was killed
            if orphan.poll() is not None:
                break
            time.sleep(0.1)
        self.assertIsNotNone(orphan.poll())
        self.assertTrue([r for r in d2.store.audit_rows() if r["event"] == "RECOVER"])
        self.assertTrue(d2.store.verify_audit()[0])

    def test_a_restarted_daemon_adopts_the_models_the_server_still_holds(self):
        srv, url = fake_ollama.start(models={"mid:7b": 4500}, capacity_mb=16384)
        try:
            OllamaAdapter(url).load("mid:7b", 4096, keep_alive="5m")
            d = Daemon(self.home, Config(tick_s=0.1, reconcile_every_s=0.1), adapter=OllamaAdapter(url))
            self.assertFalse(d.ledger.resident("mid:7b"))                          # fresh ledger: nothing known
            d.tick()
            self.assertTrue(d.ledger.resident("mid:7b"))                           # adopted, so a request is warm
            self.assertTrue([r for r in d.store.audit_rows() if r["event"] == "LEDGER_ADOPT"])
        finally:
            srv.shutdown()


class SoakTests(unittest.TestCase):
    def test_a_short_mixed_load_leaks_nothing_and_ends_clean(self):
        out = soak.run(14, sample_every=1.0)
        self.assertGreater(out["requests"]["ok"], 40)
        self.assertEqual(out["requests"]["err"], 0, out["requests"])
        self.assertEqual(out["left_in_proxy"], 0)
        self.assertTrue(out["audit_ok"])
        self.assertLessEqual(out["fd_growth"], 12, out["rows"][-3:])
        self.assertLessEqual(out["thread_growth"], 8, out["rows"][-3:])
        self.assertLess(max(r["queue"] for r in out["rows"]), 6)


if __name__ == "__main__":
    unittest.main()
