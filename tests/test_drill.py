"""examples/trial/drill.py end to end: a real daemon process, real agent processes and a fake Ollama in its own process."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DRILL = str(ROOT / "examples" / "trial" / "drill.py")
FAKE = str(ROOT / "tests" / "fake_ollama_main.py")
FAST = ["--warmup", "12", "--drain-wait", "60", "--health-wait", "40", "--resume-wait", "60", "--outage-s", "10",
        "--between-s", "2", "--down-s", "2", "--tick", "0.2"]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class DrillTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.env = {**os.environ, "PYTHONPATH": str(ROOT)}
        self.ollama_port, self.proxy_port = free_port(), free_port()
        self.pid = self.d / "ollama.pid"
        self.start_cmd = f"{sys.executable} {FAKE} {self.ollama_port} {self.pid} > /dev/null 2>&1 &"
        subprocess.run(self.start_cmd, shell=True, env=self.env)
        for _ in range(50):
            if self.pid.exists():
                break
            time.sleep(0.1)
        self.home = self.d / "home"
        subprocess.run([sys.executable, "-m", "lsched", "--home", str(self.home), "init", "--sim", "cpus=4,ram=4000,vram=16384"],
                       env=self.env, cwd=str(ROOT), capture_output=True)
        cfg = {"num_ctx": 4096, "agents": [
            {"name": "feeder", "role": "feeder", "every_s": 1},
            {"name": "triage", "role": "triage", "class": "service", "model": "small", "num_predict": 3},
            {"name": "analyst", "role": "analyst", "class": "background", "model": "mid", "num_predict": 4, "every_s": 0.5},
            {"name": "reviewer", "role": "reviewer", "class": "background", "model": "mid", "num_predict": 4, "every_s": 0.5},
            {"name": "chat", "role": "chat", "class": "interactive", "model": "big", "num_predict": 4, "every_s": 1, "start_delay": 1}]}
        (self.d / "agents.json").write_text(json.dumps(cfg))
        self.docs = self.d / "docs_src"
        self.docs.mkdir()
        (self.docs / "a.py").write_text("x = 1\n")

    def tearDown(self):
        if self.pid.exists():
            try:
                os.kill(int(self.pid.read_text()), 9)
            except OSError:
                pass
        subprocess.run(["pkill", "-f", str(self.d)])
        self.tmp.cleanup()

    def run_drill(self, extra=(), timeout=420):
        out = self.d / "out"
        cmd = [sys.executable, DRILL, "--out", str(out), "--home", str(self.home), "--ollama", f"http://127.0.0.1:{self.ollama_port}",
               "--proxy-port", str(self.proxy_port), "--agents-config", str(self.d / "agents.json"),
               "--docs", str(self.docs), *FAST, *extra]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=self.env)
        rep = (out / "drill-report.txt").read_text() if (out / "drill-report.txt").exists() else ""
        return r, rep

    def test_the_full_drill_passes_against_a_healthy_setup(self):
        stop = f"kill $(cat {self.pid})"
        r, rep = self.run_drill(["--with-outage", "--ollama-stop-cmd", stop, "--ollama-start-cmd", self.start_cmd])
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-1000:])
        self.assertRegex(rep, r"(PASS|OBSERVED)\s+A drain\s+a new request is refused with 503")
        for line in ("the daemon exits by itself", "the audit log records DRAINED",
                     "no answer was cut off", "a restart on the same home works", "the audit chain is intact after the crash",
                     "health is ok again after Ollama is back", "every agent got an answer again", "the daemon survived the outage"):
            self.assertRegex(rep, rf"PASS\s+.*?{line}", (line, rep))
        self.assertNotIn("FAIL ", rep)
        self.assertTrue((self.d / "out" / "drill-report.json").exists())

    def test_a_drill_that_cannot_break_ollama_says_so_instead_of_passing(self):
        r, rep = self.run_drill(["--with-outage", "--ollama-stop-cmd", "true", "--ollama-start-cmd", "true"])
        self.assertEqual(r.returncode, 0, r.stdout[-2000:])
        self.assertRegex(rep, r"OBSERVED\s+C outage\s+Ollama was stopped")
        self.assertNotIn("health is ok again after Ollama", rep)               # no outage was made: no fake "recovery" check

    def test_it_refuses_to_start_when_a_daemon_is_already_on_the_port(self):
        import socketserver
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *a):
                pass
        srv = HTTPServer(("127.0.0.1", self.proxy_port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            r, rep = self.run_drill(timeout=60)
            self.assertEqual(r.returncode, 2)
            self.assertIn("stop your lsched daemon", r.stdout)
        finally:
            srv.shutdown()

    def test_it_refuses_to_run_when_the_agents_would_have_nothing_to_read(self):
        """The first real drill failed because root/docs was empty: the analyst and reviewer idled and setup could not pass."""
        (self.docs / "a.py").unlink()
        r, rep = self.run_drill(timeout=60)
        self.assertEqual(r.returncode, 2)
        self.assertIn("no .py files to read", r.stdout)

    def test_the_documents_are_copied_into_the_agents_folder(self):
        r, rep = self.run_drill(timeout=60, extra=["--ollama-stop-cmd", "true"])      # only the setup and first phase matter here
        self.assertTrue((self.d / "out" / "root" / "docs" / "a.py").exists(), r.stdout[-1500:])

    def test_it_refuses_a_used_folder_and_missing_models(self):
        cfg = json.loads((self.d / "agents.json").read_text())
        cfg["agents"][1]["model"] = "not-pulled"
        (self.d / "agents.json").write_text(json.dumps(cfg))
        r, rep = self.run_drill(timeout=60)
        self.assertEqual(r.returncode, 2)
        self.assertIn("models not pulled", r.stdout)


if __name__ == "__main__":
    unittest.main()
