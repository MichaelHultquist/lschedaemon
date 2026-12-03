"""examples/trial/workday.py: the tool-using agents for the real-agents trial, against the fake Ollama (/api/chat)."""
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "examples" / "trial"))

import fake_ollama
import workday

MODELS = {"big": 9000, "mid": 4500, "small": 1300}
SCRIPT = str(ROOT / "examples" / "trial" / "workday.py")


def _cfg(url, chat=True):
    return {"base_url": url, "num_ctx": 4096, "agents": [
        {"name": "feeder", "role": "feeder", "every_s": 0.5},
        {"name": "triage", "role": "triage", "class": "service", "model": "small", "num_predict": 3},
        {"name": "analyst", "role": "analyst", "class": "background", "model": "mid", "num_predict": 4, "every_s": 0.2},
        {"name": "reviewer", "role": "reviewer", "class": "background", "model": "mid", "num_predict": 4, "every_s": 0.2},
        {"name": "chat", "role": "chat", "class": "interactive", "model": "big", "num_predict": 4, "every_s": 0.5,
         "start_delay": 0.5, "enabled": chat}]}


def _docs(root):
    d = Path(root) / "docs"
    d.mkdir(parents=True, exist_ok=True)
    (d / "a.py").write_text("def f(x):\n    return x + 1\n")
    (d / "notes.md").write_text("# notes\nhello\n")
    (d / ".hidden").mkdir()
    (d / ".hidden" / "x.py").write_text("secret = 1\n")
    return d


class WorkdayTests(unittest.TestCase):
    def _make(self, cfg, root, out="o"):
        return workday.Workday(cfg, cfg["base_url"], root, str(Path(root) / out), 3)

    def test_config_is_checked(self):
        with tempfile.TemporaryDirectory() as r:
            c = _cfg("http://x")
            c["agents"].append({**c["agents"][1]})
            with self.assertRaises(SystemExit):
                self._make(c, r)                                   # duplicate name
            c = _cfg("http://x")
            c["agents"][1]["class"] = "vip"
            with self.assertRaises(SystemExit):
                self._make(c, r)
            c = _cfg("http://x")
            c["agents"][2]["role"] = "nonsense"
            with self.assertRaises(SystemExit):
                self._make(c, r)

    def test_shipped_configs_are_valid_and_the_chat_is_off_by_default(self):
        with tempfile.TemporaryDirectory() as r:
            for name, chat_on in (("workday.json", False), ("workday.unattended.json", True)):
                cfg = json.loads((ROOT / "examples" / "trial" / name).read_text())
                wd = self._make(cfg, r)
                self.assertEqual(any(a["role"] == "chat" for a in wd.agents), chat_on, name)
                classes = {a["name"]: a.get("class") for a in wd.agents}
                self.assertEqual(classes["triage"], "service")
                self.assertEqual(classes["analyst"], "background")

    def test_an_empty_docs_folder_is_warned_about(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as r:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self._make(_cfg("http://x"), r)
            self.assertIn("has no .py/.md/.txt files", buf.getvalue())
            _docs(r)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self._make(_cfg("http://x"), r)
            self.assertNotIn("warning", buf.getvalue())

    def test_the_small_card_configs_use_only_the_two_small_models(self):
        import json
        d = ROOT / "examples" / "trial"
        for name, chat_on in (("workday.small.json", False), ("workday.small.unattended.json", True), ("workday.small.drill.json", True)):
            cfg = json.loads((d / name).read_text())
            models = {a["model"] for a in cfg["agents"] if a.get("enabled", True) and a.get("model")}
            self.assertEqual(models, {"qwen2.5:7b", "llama3.2:1b"}, name)
            chat = [a for a in cfg["agents"] if a["role"] == "chat"][0]
            self.assertEqual(chat.get("enabled", True), chat_on, name)
            self.assertEqual(cfg["num_ctx"], 4096, name)

    def test_the_3b_configs_use_only_the_3b_and_1b_models(self):
        import json
        d = ROOT / "examples" / "trial"
        for name, chat_on in (("workday.3b.json", False), ("workday.3b.unattended.json", True), ("workday.3b.drill.json", True)):
            cfg = json.loads((d / name).read_text())
            models = {a["model"] for a in cfg["agents"] if a.get("enabled", True) and a.get("model")}
            self.assertEqual(models, {"qwen2.5:3b", "llama3.2:1b"}, name)
            chat = [a for a in cfg["agents"] if a["role"] == "chat"][0]
            self.assertEqual(chat.get("enabled", True), chat_on, name)
            self.assertEqual(cfg["num_ctx"], 4096, name)

    def test_tools_stay_inside_the_docs_folder(self):
        with tempfile.TemporaryDirectory() as r:
            _docs(r)
            (Path(r) / "secret.txt").write_text("top secret")
            wd = self._make(_cfg("http://x"), r)
            self.assertIn("a.py", wd.run_tool("list_files", {}))
            self.assertNotIn("x.py", wd.run_tool("list_files", {}))          # hidden folders are skipped
            self.assertIn("return x + 1", wd.run_tool("read_file", {"path": "a.py"}))
            self.assertTrue(wd.run_tool("read_file", {"path": "../secret.txt"}).startswith("error"))
            self.assertTrue(wd.run_tool("read_file", {"path": "/etc/passwd"}).startswith("error"))
            self.assertTrue(wd.run_tool("nope", {}).startswith("error"))
            msg = wd.run_tool("write_note", {"title": "../../evil name", "text": "hi"})
            saved = list((Path(r) / "notes").glob("*.md"))
            self.assertEqual(len(saved), 1, msg)
            self.assertEqual(saved[0].parent, Path(r) / "notes")              # no path escape through the title

    def test_a_tool_written_note_goes_to_the_agents_own_folder(self):
        """The reviewer's write_note used to land in notes/, so reviews/ looked nearly empty after a long run."""
        with tempfile.TemporaryDirectory() as r:
            _docs(r)
            wd = self._make(_cfg("http://x"), r)
            reply = {"message": {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "write_note", "arguments": {"title": "t", "text": "body"}}}]},
                "ttft": 0.1, "total": 0.1, "tokens": 1, "error": None}
            wd.call = lambda *a, **k: reply
            reviewer = next(a for a in wd.agents if a["role"] == "reviewer")
            analyst = next(a for a in wd.agents if a["role"] == "analyst")
            wd.tool_agent(reviewer, "review", "reviews")
            wd.tool_agent(analyst, "analyse", "notes")
            self.assertEqual(len(list((Path(r) / "reviews").glob("*.md"))), 1)
            self.assertEqual(len(list((Path(r) / "notes").glob("*.md"))), 1)

    def _run(self, chat=True, duration=7):
        srv, url = fake_ollama.start(models=MODELS, capacity_mb=16384)
        try:
            with tempfile.TemporaryDirectory() as r:
                _docs(r)
                cf = Path(r) / "c.json"
                cf.write_text(json.dumps(_cfg(url, chat)))
                out = Path(r) / "out"
                p = subprocess.run([sys.executable, SCRIPT, str(cf), "--root", r, "--out", str(out), "--duration", str(duration)],
                                   capture_output=True, text=True, timeout=90)
                self.assertEqual(p.returncode, 0, p.stderr)
                logs = {f.stem: [json.loads(x) for x in f.read_text().splitlines()] for f in out.glob("*.jsonl")}
                return json.loads((out / "summary.json").read_text()), logs, p.stdout, Path(r)
        finally:
            srv.shutdown()

    def test_the_day_runs_end_to_end(self):
        res, logs, stdout, r = self._run()
        for name in ("triage", "analyst", "reviewer", "chat"):
            self.assertGreater(res[name]["calls"], 0, (name, res))
            self.assertEqual(res[name]["errors"], 0, (name, res))
        self.assertEqual(res["chat"]["class"], "interactive")
        self.assertIsNotNone(res["chat"]["ttft_median_s"])                    # the chat is streamed: first-token time exists
        self.assertGreater(res["outputs"]["tickets_triaged"], 0)
        self.assertGreater(res["outputs"]["notes"], 0)                        # a tool loop ran and a note was saved
        self.assertGreater(res["outputs"]["reviews"], 0)
        # the tool loop made several calls per file: the fake answers two tool calls before plain text
        self.assertTrue(any(x["what"].startswith("analyst:") for x in logs["analyst"]))
        self.assertIn("outputs:", stdout)
        self.assertLess(res["outputs"]["tickets_waiting"], 6)                 # triage keeps up with the feeder

    def test_the_reviewer_only_reads_python_files(self):
        res, logs, _, _ = self._run(chat=False, duration=5)
        self.assertNotIn("chat", res)
        rows = logs["reviewer"]
        self.assertTrue(rows)
        self.assertTrue(all(x["what"].endswith(".py") for x in rows), rows)

    def test_class_and_client_headers_are_sent(self):
        seen = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                seen.append((self.path, self.headers.get("X-Lsched-Class"), self.headers.get("X-Lsched-Client")))
                b = json.dumps({"message": {"role": "assistant", "content": "ok"}, "done": True}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            r = workday.chat(f"http://127.0.0.1:{srv.server_address[1]}", "m", [{"role": "user", "content": "hi"}],
                             "background", "workday-analyst")
            self.assertIsNone(r["error"])
            self.assertEqual(seen, [("/api/chat", "background", "workday-analyst")])
        finally:
            srv.shutdown()

    def test_a_503_is_retried_and_a_dead_server_is_an_error_not_a_crash(self):
        n = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                n.append(1)
                if len(n) == 1:
                    self.send_response(503)
                    self.send_header("Retry-After", "0")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                b = json.dumps({"message": {"role": "assistant", "content": "ok"}, "done": True}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            r = workday.chat(f"http://127.0.0.1:{srv.server_address[1]}", "m", [{"role": "user", "content": "hi"}], "service", "c")
            self.assertIsNone(r["error"])
            self.assertEqual(len(n), 2)
        finally:
            srv.shutdown()
        r = workday.chat("http://127.0.0.1:9", "m", [{"role": "user", "content": "hi"}], "service", "c")
        self.assertIsNotNone(r["error"])

    def test_an_agent_that_crashes_is_logged_and_restarted(self):
        with tempfile.TemporaryDirectory() as r:
            wd = self._make(_cfg("http://127.0.0.1:9"), r)
            n = []

            def boom(a):
                n.append(1)
                if len(n) == 1:
                    raise RuntimeError("bug")
                wd.stop.wait(5)
            wd.sleep = lambda s: None
            wd._guard(boom, wd.agents[1])
            self.assertEqual(len(n), 2)
            rows = [json.loads(x) for x in (Path(r) / "o" / "triage.jsonl").read_text().splitlines()]
            self.assertIn("RuntimeError", rows[0]["error"])
            self.assertEqual(workday.summarise(str(Path(r) / "o"))["triage"]["errors"], 1)

    def test_a_used_out_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as r:
            out = Path(r) / "out"
            out.mkdir()
            (out / "triage.jsonl").write_text("{}\n")
            cf = Path(r) / "c.json"
            cf.write_text(json.dumps(_cfg("http://127.0.0.1:9")))
            p = subprocess.run([sys.executable, SCRIPT, str(cf), "--root", r, "--out", str(out), "--duration", "1"],
                               capture_output=True, text=True, timeout=30)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("new --out", p.stderr)


class ConfigFallbackTests(unittest.TestCase):
    def test_toml_config_falls_back_to_tomli_on_old_python(self):
        import importlib
        import tomllib
        sys.path.insert(0, str(ROOT))
        from lsched import cli
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "l.toml"
            p.write_text('[run]\nproxy-hold = 90\n[classes]\n"ollama" = "interactive"\n')
            saved = sys.modules.get("tomllib", "absent")
            sys.modules["tomllib"] = None                      # makes `import tomllib` raise ImportError
            sys.modules["tomli"] = tomllib
            try:
                run, cls = cli.load_config_file(p)
            finally:
                sys.modules.pop("tomli", None)
                if saved == "absent":
                    sys.modules.pop("tomllib", None)
                else:
                    sys.modules["tomllib"] = saved
            self.assertEqual(cls, {"ollama": "interactive"})
            self.assertEqual(run["proxy_hold"], 90)
            sys.modules["tomllib"] = None
            try:
                with self.assertRaises(SystemExit):
                    cli.load_config_file(p)                    # neither parser: a clear message, not a traceback
            finally:
                sys.modules["tomllib"] = saved if saved != "absent" else tomllib


if __name__ == "__main__":
    unittest.main()
