import tempfile, unittest, io, contextlib
from pathlib import Path
from lsched.store import Store
from lsched.report import build_report, render_report
from lsched import cli


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.s = Store(Path(self.d) / "lsched.db")

    def _fill(self):
        a = self.s.audit
        a("REQ_ADMIT", None, {"class": "interactive", "model": "m", "wait_s": 12.5, "cold": True, "evicted": ["x"]}, 100.0)
        a("REQ_ADMIT", None, {"class": "interactive", "model": "m", "wait_s": 1.5, "cold": False, "evicted": []}, 101.0)
        a("REQ_ADMIT", None, {"class": "service", "model": "r", "wait_s": 0.2, "cold": True, "evicted": []}, 102.0)
        a("MODEL_EVICT", None, {"gpu": 0, "model": "x", "for_request": "m"}, 100.0)
        a("MODEL_PRELOAD", None, {"model": "r", "load_s": 3.0}, 90.0)
        a("MODEL_LOAD", 1, {"model": "m"}, 95.0)
        a("PRELOAD_SKIPPED", None, {"model": "big", "why": "does not fit"}, 91.0)
        a("PREEMPT", 1, {"for_job": 2}, 110.0)

    def test_summary_numbers(self):
        self._fill()
        r = build_report(self.s)
        i = r["requests_slow_or_disruptive"]["interactive"]
        self.assertEqual((i["n"], i["max_wait_s"], i["cold"], i["evicted_something"]), (2, 12.5, 1, 1))
        self.assertEqual(r["model_evictions"], {"x": 1})
        self.assertEqual(r["events"]["PREEMPT"], 1)
        self.assertTrue(r["audit_intact"])
        txt = render_report(r)
        self.assertIn("interactive", txt)
        self.assertIn("skipped 1", txt)

    def test_since_filters(self):
        self._fill()
        r = build_report(self.s, since_ts=105.0)
        self.assertEqual(r["rows"], 1)
        self.assertEqual(r["requests_slow_or_disruptive"], {})

    def test_empty_store(self):
        self.assertIn("none", render_report(build_report(self.s)))

    def test_cli(self):
        self._fill()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(["--home", self.d, "report"])
        self.assertIn("audit rows: 8", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
