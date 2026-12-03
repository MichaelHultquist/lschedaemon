"""--proxy-protect-interactive: new background requests wait while an interactive request is being answered."""
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lsched.report import build_report, render_report
from test_proxy import ProxyBase


class ProtectInteractiveTests(ProxyBase):
    def _chat_then_batch(self, delay=0.4, chat_tokens=200):
        """A ~2 s chat answer on the 1B; a short background request on the 7B `delay` s after it started."""
        self.spawn("chat", "tiny:1b", "interactive", n=chat_tokens)
        time.sleep(delay)
        self.spawn("batch", "mid:7b", "background", n=2)
        self.join()
        return self.results["chat"], self.results["batch"]

    def test_off_by_default_the_batch_request_runs_beside_the_chat(self):
        chat, batch = self._chat_then_batch()
        self.assertLess(batch["end"], chat["end"])               # finished while the chat was still being answered
        self.assertLess(batch["wait"], 0.5)
        self.assertEqual(self.gate.counts["protect_held"], 0)

    def test_on_the_batch_request_waits_for_the_chat_answer_to_finish(self):
        self.gate.protect_interactive = True
        chat, batch = self._chat_then_batch()
        self.assertEqual((chat["status"], batch["status"]), (200, 200))
        self.assertGreaterEqual(batch["end"], chat["end"])       # not admitted before the chat finished
        self.assertGreater(batch["wait"], 1.0)
        self.assertEqual(self.gate.counts["protect_held"], 1)

    def test_it_gives_way_to_the_starvation_bound(self):
        self.gate.protect_interactive = True
        self.gate.max_wait_s = 0.6
        chat, batch = self._chat_then_batch(chat_tokens=300)     # a ~3 s answer
        self.assertLess(batch["end"], chat["end"])               # released after max_wait_s, beside the chat
        self.assertGreaterEqual(batch["wait"], 0.5)

    def test_the_interactive_request_itself_is_never_held(self):
        self.gate.protect_interactive = True
        self.spawn("batch", "mid:7b", "background", n=60)        # background already running (~3 s)
        time.sleep(0.4)
        t0 = time.time()
        chat = self.post("tiny:1b", "interactive", n=2)
        self.assertLess(time.time() - t0, 1.0)
        self.assertLess(chat["wait"], 0.5)
        self.join()
        self.assertEqual(self.results["batch"]["status"], 200)   # and the running batch request was not cut short
        self.assertEqual(sum(1 for x in self.results["batch"]["lines"] if not x.get("done")), 60)

    def test_service_requests_are_not_held(self):
        self.gate.protect_interactive = True
        self.spawn("chat", "tiny:1b", "interactive", n=200)
        time.sleep(0.4)
        r = self.post("mid:7b", "service", n=2)
        self.assertLess(r["wait"], 0.5)
        self.join()
        self.assertEqual(self.gate.counts["protect_held"], 0)

    def test_a_held_request_blocks_nobody_behind_it(self):
        self.gate.protect_interactive = True
        self.spawn("chat", "tiny:1b", "interactive", n=200)
        time.sleep(0.3)
        self.spawn("held", "mid:7b", "background", n=2)
        time.sleep(0.3)
        t0 = time.time()
        r = self.post("big:14b", "service", n=2)                 # conflicts with the 7B: still must not queue behind it
        self.assertLess(time.time() - t0, 1.2)
        self.join()
        self.assertEqual(self.results["held"]["status"], 200)

    def test_many_chats_in_a_row_do_not_starve_the_batch_for_ever(self):
        """Two chat users whose answers overlap: there is never a moment with no interactive request answering."""
        import threading
        self.gate.protect_interactive = True
        self.gate.max_wait_s = 1.0
        stop = time.time() + 5.0

        def chats():
            while time.time() < stop:
                self.post("tiny:1b", "interactive", n=60)        # ~0.6 s answers, back to back
        ts = [threading.Thread(target=chats, daemon=True) for _ in range(2)]
        ts[0].start()
        time.sleep(0.3)
        ts[1].start()
        time.sleep(0.3)
        b = self.post("mid:7b", "background", n=2)
        self.assertEqual(b["status"], 200)
        self.assertLess(time.time(), stop - 1.0)                 # served well before the chats stopped
        self.assertGreaterEqual(b["wait"], 0.9)                  # ... but only once the bound had passed
        for t in ts:
            t.join(10)

    def test_the_hold_is_audited_and_reported(self):
        self.gate.protect_interactive = True
        self._chat_then_batch()
        rep = build_report(self.d.store)
        self.assertEqual(rep["protect_held"]["n"], 1)
        self.assertGreater(rep["protect_held"]["max_s"], 1.0)
        self.assertIn("held while an interactive one was answering", render_report(rep))
        self.assertIn(b"lsched_proxy_protect_held_total 1", self.get("/lsched/metrics")[1])

    def test_it_can_be_switched_with_tune_without_a_restart(self):
        self.assertFalse(self.gate.protect_interactive)
        self.d.store.set_meta("tune", json.dumps({"protect_interactive": True}))
        self.d._operator(time.time())
        self.assertTrue(self.gate.protect_interactive)
        self.d.store.set_meta("tune", json.dumps({"protect_interactive": False}))
        self.d._operator(time.time())
        self.assertFalse(self.gate.protect_interactive)

    def test_the_tune_command_writes_it(self):
        env = {"PYTHONPATH": str(ROOT)}
        import os
        run = lambda *a: subprocess.run([sys.executable, "-m", "lsched", "--home", str(self.home), *a], capture_output=True,
                                        text=True, env={**os.environ, **env})
        r = run("tune", "--proxy-protect-interactive", "on")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(self.d.store.get_meta("tune"))["protect_interactive"], True)
        run("tune", "--proxy-protect-interactive", "off")
        self.assertEqual(json.loads(self.d.store.get_meta("tune"))["protect_interactive"], False)


if __name__ == "__main__":
    unittest.main()
