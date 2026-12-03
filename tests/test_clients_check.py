"""examples/trial/clients_check.py against the proxy in front of the fake server."""
import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "examples" / "trial"))

import clients_check  # noqa: E402
from test_proxy import ProxyBase  # noqa: E402


class ClientsCheckTests(ProxyBase):
    def _run(self, model="tiny:1b"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = clients_check.main(["--base", f"http://127.0.0.1:{self.px.port}", "--model", model])
        return code, buf.getvalue()

    def test_every_protocol_check_passes_through_the_proxy(self):
        code, out = self._run()
        self.assertEqual(code, 0, out)
        for name in ("/api/generate, streamed", "/api/chat, streamed", "/v1/chat/completions, streamed (SSE)",
                     "/v1/chat/completions, not streamed", "an unknown model gets an error"):
            self.assertRegex(out, r"PASS\s+" + __import__("re").escape(name))
        self.assertNotIn("FAIL", out)

    def test_a_request_that_bypasses_lsched_is_a_failure(self):
        """A model the proxy cannot account for is forwarded without X-Lsched-Wait; the check must call that a FAIL."""
        import fake_ollama
        fake_ollama.MODELS["mystery:1b"] = 1                # size unknown to the proxy -> passthrough
        self.px.sizes = {}
        code, out = self._run("mystery:1b")
        self.assertEqual(code, 1, out)
        self.assertIn("bypassed lsched", out)

    def test_an_unreachable_proxy_is_reported_not_a_traceback(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = clients_check.main(["--base", "http://127.0.0.1:9"])
        self.assertEqual(code, 2)
        self.assertIn("cannot reach the proxy", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
