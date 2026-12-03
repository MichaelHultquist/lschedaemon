"""The multi-agent desk workload (examples/agents/desk.py) runs against the fake Ollama server."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "examples" / "agents"))

import desk
import fake_ollama

MODELS = {"big": 9000, "mid": 4500, "small": 1300}


def _cfg(url, duration=6, reviewer=True):
    agents = [
        {"name": "assistant", "role": "assistant", "class": "interactive", "model": "big", "every_s": 1,
         "num_predict": 4, "start_delay": 1},
        {"name": "router", "role": "router", "class": "service", "model": "small", "num_predict": 3},
        {"name": "ingest", "role": "ingest", "class": "background", "model": "mid", "num_predict": 5, "max_backlog": 3},
        {"name": "tagger", "role": "tagger", "class": "background", "model": "mid", "num_predict": 3}]
    if reviewer:
        agents.append({"name": "reviewer", "role": "reviewer", "class": "background", "model": "big", "num_predict": 4})
    return {"base_url": url, "num_ctx": 4096, "duration_s": duration, "agents": agents}


def _corpus(d):
    (d / "a.py").write_text("def f(x):\n    return x + 1\n" * 30)
    (d / "notes.md").write_text("# Notes\nSome text about the project.\n" * 20)
    (d / "skip.bin").write_bytes(b"\x00\x01")
    (d / ".hidden").mkdir()
    (d / ".hidden" / "x.py").write_text("secret = 1\n")


class DeskTests(unittest.TestCase):
    def test_chunking_respects_the_size_and_loses_nothing(self):
        text = "".join(f"line {i}\n" for i in range(200))
        parts = desk.chunk_text(text, 100)
        self.assertTrue(all(len(p) <= 100 for p in parts))
        self.assertEqual("".join(parts), text)
        self.assertEqual(desk.chunk_text("   \n", 100), [])

    def test_corpus_skips_hidden_dirs_and_other_file_types(self):
        with tempfile.TemporaryDirectory() as d:
            _corpus(Path(d))
            items = desk.load_corpus(d, 200)
            files = {i["file"] for i in items}
            self.assertEqual(files, {"a.py", "notes.md"})
            self.assertGreater(len(items), 2)
            self.assertEqual([i["file"] for i in items], [i["file"] for i in desk.load_corpus(d, 200)])   # fixed seed

    def test_config_needs_the_core_roles(self):
        cfg = _cfg("http://x")
        cfg["agents"] = [a for a in cfg["agents"] if a["role"] != "tagger"]
        with self.assertRaises(SystemExit):
            desk.Desk(cfg, "http://x", 1, tempfile.mkdtemp(), [{"file": "a", "part": 1, "text": "t"}])
        cfg = _cfg("http://x")
        cfg["agents"][0]["role"] = "nonsense"
        with self.assertRaises(SystemExit):
            desk.Desk(cfg, "http://x", 1, tempfile.mkdtemp(), [{"file": "a", "part": 1, "text": "t"}])

    def _run(self, reviewer=True):
        srv, url = fake_ollama.start(models=MODELS, capacity_mb=16384)
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                (d / "corpus").mkdir()
                _corpus(d / "corpus")
                cf = d / "c.json"
                cf.write_text(json.dumps(_cfg(url, reviewer=reviewer)))
                out = d / "out"
                r = subprocess.run([sys.executable, str(ROOT / "examples" / "agents" / "desk.py"), str(cf),
                                    "--corpus", str(d / "corpus"), "--chunk-chars", "200", "--out", str(out)],
                                   capture_output=True, text=True, timeout=90)
                self.assertEqual(r.returncode, 0, r.stderr)
                return json.loads((out / "summary.json").read_text()), r.stdout
        finally:
            srv.shutdown()

    def test_the_pipeline_runs_end_to_end(self):
        res, stdout = self._run()
        for name in ("assistant", "router", "ingest", "tagger", "reviewer"):
            self.assertGreater(res[name]["calls"], 0, (name, res))
            self.assertEqual(res[name]["errors"], 0, (name, res))
        self.assertEqual(res["router"]["class"], "service")
        pipe = res["pipeline"]
        self.assertGreater(pipe["tagged"], 0)
        self.assertGreater(pipe["questions_answered"], 0)
        self.assertGreater(pipe["reviewed"], 0)                # the corpus has Python chunks
        self.assertLessEqual(pipe["tagged"], pipe["ingested"])
        self.assertIn("e2e_median_s", pipe)
        self.assertIn("pipeline:", stdout)
        # the router is called for finished items AND for the assistant's messages: more calls than items
        self.assertGreaterEqual(res["router"]["calls"], pipe["ingested"])

    def test_reviewer_is_optional(self):
        res, _ = self._run(reviewer=False)
        self.assertNotIn("reviewer", res)
        self.assertEqual(res["pipeline"]["reviewed"], 0)
        self.assertGreater(res["pipeline"]["tagged"], 0)

    def test_several_chat_users_run_side_by_side(self):
        """Two assistants with different names are two interactive users: each logs its own calls, neither replaces the other."""
        srv, url = fake_ollama.start(models=MODELS, capacity_mb=16384)
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                (d / "corpus").mkdir()
                _corpus(d / "corpus")
                cfg = _cfg(url, reviewer=False)
                a = cfg["agents"][0]
                a.update(name="chat-a", start_delay=0)
                cfg["agents"].append({**a, "name": "chat-b", "start_delay": 0.5})
                cf = d / "c.json"
                cf.write_text(json.dumps(cfg))
                out = d / "out"
                r = subprocess.run([sys.executable, str(ROOT / "examples" / "agents" / "desk.py"), str(cf),
                                    "--corpus", str(d / "corpus"), "--chunk-chars", "200", "--out", str(out)],
                                   capture_output=True, text=True, timeout=90)
                self.assertEqual(r.returncode, 0, r.stderr)
                res = json.loads((out / "summary.json").read_text())
                for name in ("chat-a", "chat-b"):
                    self.assertGreater(res[name]["calls"], 0, res)
                    self.assertEqual(res[name]["class"], "interactive")
                self.assertEqual(res["pipeline"]["questions_answered"], res["chat-a"]["calls"] + res["chat-b"]["calls"])
        finally:
            srv.shutdown()

    def test_agent_names_must_be_unique(self):
        cfg = _cfg("http://x")
        cfg["agents"].append({**cfg["agents"][0]})               # a second agent called "assistant"
        with self.assertRaises(SystemExit):
            desk.Desk(cfg, "http://x", 1, tempfile.mkdtemp(), [{"file": "a", "part": 1, "text": "t"}])

    def test_the_shipped_configs_are_valid(self):
        for name in ("desk.json", "desk.nemo.json", "desk.review7b.json", "desk.2users.json"):
            cfg = json.loads((ROOT / "examples" / "agents" / name).read_text())
            desk.Desk(cfg, "http://x", 1, tempfile.mkdtemp(), [{"file": "a", "part": 1, "text": "t"}])
        two = json.loads((ROOT / "examples" / "agents" / "desk.2users.json").read_text())
        self.assertEqual(sum(1 for a in two["agents"] if a["role"] == "assistant"), 2)

    def test_a_call_still_in_flight_is_recorded_not_dropped(self):
        """A stalled call must show up in the summary as an error; hiding it would hide the very thing being tested."""
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Hang(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                time.sleep(30)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Hang)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                items = [{"file": "a.py", "part": 1, "text": "x = 1"}]
                cfg = _cfg(f"http://127.0.0.1:{srv.server_address[1]}", reviewer=False)
                cfg["agents"][0]["start_delay"] = 0
                dk = desk.Desk(cfg, cfg["base_url"], 2, str(d), items, grace=1.0)
                t0 = time.time()
                dk.run()
                self.assertLess(time.time() - t0, 10)          # did not wait for the 30 s hang
                res = desk.summarise(str(d))
                self.assertTrue(res)
                self.assertTrue(any(s["errors"] >= 1 for s in res.values()), res)
                rows = [json.loads(line) for f in d.glob("*.jsonl") for line in f.read_text().splitlines()]
                self.assertTrue(any("unfinished" in (r.get("error") or "") for r in rows), rows)
        finally:
            srv.shutdown()

    def test_a_dead_server_does_not_crash_or_spin(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg("http://127.0.0.1:9", duration=3, reviewer=False)
            dk = desk.Desk(cfg, cfg["base_url"], 3, d, [{"file": "a.py", "part": 1, "text": "x"}], grace=2.0)
            dk.run()
            n = sum(len(f.read_text().splitlines()) for f in Path(d).glob("*.jsonl"))
            self.assertLess(n, 60)                             # backs off after errors instead of hammering


if __name__ == "__main__":
    unittest.main()
