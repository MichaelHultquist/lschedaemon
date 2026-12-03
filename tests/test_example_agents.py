"""The example agent workload (examples/agents) runs against the fake Ollama server and produces a summary."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "examples" / "agents"))

import fake_ollama
import run_agents


class ExampleAgentTests(unittest.TestCase):
    def test_workload_runs_and_summarises(self):
        srv, url = fake_ollama.start(models={"big": 9000, "small": 1300}, capacity_mb=16384)
        try:
            with tempfile.TemporaryDirectory() as d:
                cfg = {"base_url": url, "num_ctx": 4096, "duration_s": 5, "agents": [
                    {"name": "chat", "kind": "chat", "class": "interactive", "model": "big", "every_s": 1, "num_predict": 4},
                    {"name": "router", "kind": "router", "class": "service", "model": "small", "every_s": 1, "num_predict": 3},
                    {"name": "batch", "kind": "batch", "class": "background", "model": "big", "num_predict": 6}]}
                cf = Path(d) / "c.json"
                cf.write_text(json.dumps(cfg))
                out = Path(d) / "out"
                r = subprocess.run([sys.executable, str(ROOT / "examples" / "agents" / "run_agents.py"), str(cf), "--out", str(out)],
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                res = json.loads((out / "summary.json").read_text())
                self.assertEqual(set(res), {"chat", "router", "batch"})
                self.assertTrue(all(s["calls"] > 0 and s["errors"] == 0 for s in res.values()), res)
                self.assertEqual(res["router"]["class"], "service")
                self.assertIn("chat", r.stdout)
        finally:
            srv.shutdown()

    def test_a_dead_server_is_reported_as_errors_not_a_crash(self):
        import agent_common
        r = agent_common.generate("http://127.0.0.1:9", "m", "hi", "service", "t", retries=0, timeout=2)
        self.assertIsNotNone(r["error"])
        self.assertIsNone(r["ttft"])

    def _stub_server(self, done_extra):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for line in ({"response": "hi", "done": False}, {"response": "", "done": True, "eval_count": 1, **done_extra}):
                    self.wfile.write((json.dumps(line) + "\n").encode())

            def log_message(self, *a):
                pass
        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}"

    def test_ollamas_own_timings_are_kept_when_it_reports_them(self):
        import agent_common
        srv, url = self._stub_server({"load_duration": 2_500_000_000, "prompt_eval_duration": 700_000_000,
                                      "eval_duration": 4_000_000_000, "total_duration": 7_300_000_000})
        try:
            r = agent_common.generate(url, "m", "hi", "interactive", "t")
            self.assertEqual((r["load_s"], r["prompt_s"], r["decode_s"], r["server_s"]), (2.5, 0.7, 4.0, 7.3))
        finally:
            srv.shutdown()

    def test_no_timings_is_fine(self):
        import agent_common
        srv, url = self._stub_server({})
        try:
            r = agent_common.generate(url, "m", "hi", "interactive", "t")
            self.assertIsNone(r["error"])
            self.assertNotIn("prompt_s", r)
        finally:
            srv.shutdown()

    def test_the_summary_says_where_the_first_token_time_went(self):
        with tempfile.TemporaryDirectory() as d:
            rows = [{"agent": "chat", "cls": "interactive", "model": "m", "n": i, "ttft": t, "total": t + 5, "tokens": 10,
                     "error": None, "load_s": ld, "prompt_s": pr}
                    for i, (t, ld, pr) in enumerate([(1.0, 0.0, 0.8), (1.1, 0.0, 0.9), (12.0, 0.0, 0.9), (14.0, 9.0, 1.0)])]
            Path(d, "chat.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            res = run_agents.summarise(d)
            sv = res["chat"]["server"]
            self.assertEqual(sv["load_max_s"], 9.0)
            self.assertEqual(sv["prompt_max_s"], 1.0)
            self.assertAlmostEqual(sv["other_max_s"], 11.1, places=2)    # 12.0 - 0 - 0.9: waited, not loading or evaluating
            self.assertAlmostEqual(sv["other_median_s"], 2.1, places=2)       # median of 0.2, 0.2, 4.0 (ttft minus load minus prompt), 11.1
            self.assertIn("calls", res["chat"])                          # the existing fields are unchanged

    def test_summary_percentiles(self):
        self.assertEqual(run_agents.q([1, 2, 3, 4, 5], .9), 5)
        self.assertIsNone(run_agents.q([], .5))


if __name__ == "__main__":
    unittest.main()
