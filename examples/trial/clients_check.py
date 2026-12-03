#!/usr/bin/env python3
"""Do real client protocols work through the lsched proxy?  Standard library only; the `ollama` and `openai` Python
packages are tried too when installed (otherwise SKIPPED).

    python3 examples/trial/clients_check.py --model qwen2.5:3b                 # proxy on http://127.0.0.1:11435

Each check sends a small request in the exact shape a client uses and says PASS or FAIL. A PASS on a managed request also
needs the proxy's X-Lsched-Wait header: it proves the request was queued and admitted by lsched, not passed straight through.
Exit code 1 if anything FAILED. Uses one loaded model (default qwen2.5:3b); it makes about ten very short generations.
"""
import argparse
import http.client
import json
import sys
import time
from urllib.parse import urlparse


class Check:
    def __init__(self, base: str, model: str, cls: str):
        u = urlparse(base if "://" in base else "http://" + base)
        self.host, self.port, self.model, self.cls = u.hostname, u.port or 80, model, cls
        self.base = f"http://{self.host}:{self.port}"
        self.rows: list = []

    def req(self, method, path, body=None, timeout=180):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        hdrs = {"X-Lsched-Class": self.cls, "X-Lsched-Client": "clients_check"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, data, hdrs)
        r = conn.getresponse()
        raw = r.read()
        out = (r.status, {k.lower(): v for k, v in r.getheaders()}, raw)
        conn.close()
        return out

    def record(self, name, ok, detail="", skipped=False):
        self.rows.append(("SKIPPED" if skipped else ("PASS" if ok else "FAIL"), name, detail))

    def run(self, name, fn, managed=False):
        t0 = time.time()
        try:
            res = fn()
            ok, detail = res if isinstance(res, tuple) else (bool(res), "")
            if ok and managed and detail.startswith("NOWAIT"):
                ok, detail = False, "no X-Lsched-Wait header: the request bypassed lsched"
            self.record(name, ok, (detail + f" ({time.time() - t0:.1f}s)").strip())
        except Exception as e:  # noqa: BLE001 - a check must never stop the others
            self.record(name, False, f"{type(e).__name__}: {e}"[:200])

    # -- raw protocol checks -------------------------------------------------------------------------------------
    def c_root(self):
        st, _, raw = self.req("GET", "/")
        return st == 200 and b"Ollama is running" in raw, f"HTTP {st}"

    def c_head(self):
        st, h, _ = self.req("HEAD", "/")
        return st == 200, f"HTTP {st}"

    def c_tags(self):
        st, _, raw = self.req("GET", "/api/tags")
        names = [m.get("name") for m in json.loads(raw).get("models", [])]
        return st == 200 and any(n == self.model or n == self.model + ":latest" for n in names), f"{len(names)} models listed"

    def c_generate(self):
        st, h, raw = self.req("POST", "/api/generate", {"model": self.model, "prompt": "Say hi.", "stream": False,
                                                       "options": {"num_predict": 8, "num_ctx": 4096}})
        d = json.loads(raw)
        ok = st == 200 and "response" in d and d.get("done") is True
        return ok, ("" if "x-lsched-wait" in h else "NOWAIT") + f"HTTP {st} wait={h.get('x-lsched-wait')}"

    def c_generate_stream(self):
        st, h, raw = self.req("POST", "/api/generate", {"model": self.model, "prompt": "Count to three.", "stream": True,
                                                       "options": {"num_predict": 12, "num_ctx": 4096}})
        lines = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
        ok = st == 200 and len(lines) >= 2 and lines[-1].get("done") is True
        return ok, ("" if "x-lsched-wait" in h else "NOWAIT") + f"{len(lines)} chunks"

    def c_chat_stream(self):
        st, h, raw = self.req("POST", "/api/chat", {"model": self.model, "stream": True, "options": {"num_predict": 12, "num_ctx": 4096},
                                                   "messages": [{"role": "user", "content": "Say hi."}]})
        lines = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
        ok = st == 200 and len(lines) >= 2 and lines[-1].get("done") is True
        return ok, ("" if "x-lsched-wait" in h else "NOWAIT") + f"{len(lines)} chunks"

    def c_chat_json(self):
        st, h, raw = self.req("POST", "/api/chat", {"model": self.model, "stream": False, "format": "json",
                                                   "options": {"num_predict": 40, "num_ctx": 4096},
                                                   "messages": [{"role": "user", "content": 'Reply with JSON {"ok": true}.'}]})
        d = json.loads(raw)
        return st == 200 and bool(d.get("message", {}).get("content") is not None), ("" if "x-lsched-wait" in h else "NOWAIT") + f"HTTP {st}"

    def c_v1_models(self):
        st, _, raw = self.req("GET", "/v1/models")
        d = json.loads(raw)
        return st == 200 and isinstance(d.get("data"), list) and len(d["data"]) > 0, f"{len(d.get('data', []))} models"

    def c_v1_chat(self):
        st, h, raw = self.req("POST", "/v1/chat/completions", {"model": self.model, "max_tokens": 8, "stream": False,
                                                              "messages": [{"role": "user", "content": "Say hi."}]})
        d = json.loads(raw)
        ok = st == 200 and d["choices"][0]["message"].get("content") is not None
        return ok, ("" if "x-lsched-wait" in h else "NOWAIT") + f"HTTP {st}"

    def c_v1_chat_stream(self):
        st, h, raw = self.req("POST", "/v1/chat/completions", {"model": self.model, "max_tokens": 8, "stream": True,
                                                              "messages": [{"role": "user", "content": "Say hi."}]})
        text = raw.decode()
        datas = [x[6:] for x in text.splitlines() if x.startswith("data: ")]
        ok = st == 200 and len(datas) >= 2 and datas[-1].strip() == "[DONE]"
        return ok, ("" if "x-lsched-wait" in h else "NOWAIT") + f"{len(datas)} events"

    def c_unknown_model(self):
        t0 = time.time()
        st, _, raw = self.req("POST", "/api/generate", {"model": "no-such-model:1b", "prompt": "x", "stream": False}, timeout=60)
        return st in (400, 404, 500, 503) and time.time() - t0 < 30, f"HTTP {st}, no hang"

    # -- the client libraries --------------------------------------------------------------------------------------
    def lib_ollama(self):
        try:
            import ollama
        except ImportError:
            return self.record("ollama-python: chat, streamed", False, "pip install ollama", skipped=True)
        c = ollama.Client(host=self.base, headers={"X-Lsched-Class": self.cls})

        def go():
            parts = [p for p in c.chat(model=self.model, messages=[{"role": "user", "content": "Say hi."}], stream=True,
                                      options={"num_predict": 12, "num_ctx": 4096})]
            return len(parts) >= 2, f"{len(parts)} chunks"
        self.run("ollama-python: chat, streamed", go)

        def go2():
            r = c.generate(model=self.model, prompt="Say hi.", options={"num_predict": 8, "num_ctx": 4096})
            return bool(r.get("response") is not None or getattr(r, "response", None) is not None), "ok"
        self.run("ollama-python: generate", go2)

        def go3():
            return bool(c.list()), "list ok"
        self.run("ollama-python: list models", go3)

    def lib_openai(self):
        try:
            import openai
        except ImportError:
            return self.record("openai client: chat, streamed", False, "pip install openai", skipped=True)
        cl = openai.OpenAI(base_url=self.base + "/v1", api_key="not-needed", default_headers={"X-Lsched-Class": self.cls})

        def go():
            parts = list(cl.chat.completions.create(model=self.model, max_tokens=12, stream=True,
                                                    messages=[{"role": "user", "content": "Say hi."}]))
            return len(parts) >= 2, f"{len(parts)} chunks"
        self.run("openai client: chat, streamed", go)

        def go2():
            r = cl.chat.completions.create(model=self.model, max_tokens=8, messages=[{"role": "user", "content": "Say hi."}])
            return r.choices[0].message.content is not None, "ok"
        self.run("openai client: chat", go2)

        def go3():
            return len(list(cl.models.list())) > 0, "ok"
        self.run("openai client: list models", go3)

    def all(self):
        self.run("GET / says Ollama is running", self.c_root)
        self.run("HEAD / (what the ollama CLI sends)", self.c_head)
        self.run("GET /api/tags lists the model", self.c_tags)
        self.run("/api/generate, not streamed", self.c_generate, managed=True)
        self.run("/api/generate, streamed", self.c_generate_stream, managed=True)
        self.run("/api/chat, streamed", self.c_chat_stream, managed=True)
        self.run("/api/chat, format json", self.c_chat_json, managed=True)
        self.run("GET /v1/models (OpenAI shape)", self.c_v1_models)
        self.run("/v1/chat/completions, not streamed", self.c_v1_chat, managed=True)
        self.run("/v1/chat/completions, streamed (SSE)", self.c_v1_chat_stream, managed=True)
        self.run("an unknown model gets an error, not a hang", self.c_unknown_model)
        self.lib_ollama()
        self.lib_openai()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:11435", help="the lsched proxy")
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--class", dest="cls", default="interactive", choices=["interactive", "service", "background"])
    a = ap.parse_args(argv)
    ck = Check(a.base, a.model, a.cls)
    try:
        ck.req("GET", "/lsched/health", timeout=5)
    except OSError as e:
        print(f"cannot reach the proxy at {ck.base}: {e}\nStart lsched first (lschedaemon run --ollama auto --proxy-port 11435 ...).")
        return 2
    ck.all()
    w = max(len(r[1]) for r in ck.rows)
    for v, name, detail in ck.rows:
        print(f"{v:8s}  {name:<{w}}  {detail}")
    f = sum(1 for r in ck.rows if r[0] == "FAIL")
    print(f"\n{sum(1 for r in ck.rows if r[0] == 'PASS')} passed, {f} failed, {sum(1 for r in ck.rows if r[0] == 'SKIPPED')} skipped")
    return 1 if f else 0


if __name__ == "__main__":
    sys.exit(main())
