"""A tiny fake Ollama server (just enough API) for dry-running the smoke test
on machines without Ollama or a GPU. Not used by the real-hardware run."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = {"tiny:1b": 1000 * 1048576, "small:3b": 2000 * 1048576}
LOAD_S = 0.4
CAPACITY = None      # bytes; if set, loading a model that doesn't fit evicts the others (like Ollama)
NEWCOMER_LIMIT = None   # bytes; if set, a newcomer bigger than every resident model evicts them all above this total
TOK_S = 0.03
FRAC = {}            # model -> fraction of its size that is on the GPU (default 1.0); < 1 simulates a CPU spill
TOK_BY = {}          # model -> seconds per token override (spilled models are much slower)
WAIT_IDLE = False    # like the real server: a load that needs room waits for an IDLE model to unload, it never drops a busy one
WAIT_IDLE_MAX = 25.0


class State:
    loaded = {}          # name -> size bytes
    cpu = set()          # loaded models running on the CPU only (num_gpu 0): no VRAM
    lock = threading.Lock()
    busy = {}            # model -> requests being answered right now


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_HEAD(self):                       # like Ollama: HEAD / answers 200 with the length of "Ollama is running"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", "17")
        self.end_headers()

    def do_GET(self):
        if self.path == "/":
            b = b"Ollama is running"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            return self.wfile.write(b)
        if self.path == "/api/version":
            return self._send({"version": "0.0-fake"})
        if self.path == "/api/tags":
            return self._send({"models": [{"name": n, "size": s} for n, s in MODELS.items()]})
        if self.path == "/v1/models":
            return self._send({"object": "list", "data": [{"id": n, "object": "model"} for n in MODELS]})
        if self.path == "/api/ps":
            with State.lock:
                return self._send({"models": [{"name": n, "size": s,
                                               "size_vram": 0 if n in State.cpu else int(s * FRAC.get(n, 1.0))}
                                              for n, s in State.loaded.items()]})
        self._send({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        model = body.get("model")
        if model not in MODELS:
            return self._send({"error": f"model '{model}' not found"}, 404)
        if body.get("keep_alive") in (0, "0"):
            with State.lock:
                State.loaded.pop(model, None)
                State.cpu.discard(model)
            return self._send({"model": model, "done": True, "done_reason": "unload"})
        with State.lock:
            cold = model not in State.loaded
        if cold:
            time.sleep(LOAD_S)
            if WAIT_IDLE and CAPACITY is not None and body.get("options", {}).get("num_gpu") != 0:
                deadline = time.time() + WAIT_IDLE_MAX
                while True:
                    with State.lock:
                        if sum(v for k, v in State.loaded.items() if k not in State.cpu) + MODELS[model] <= CAPACITY:
                            break
                        idle = [k for k in State.loaded if k not in State.cpu and State.busy.get(k, 0) == 0]
                        if idle:
                            State.loaded.pop(idle[0])
                            continue
                    if time.time() > deadline:
                        break
                    time.sleep(0.05)
            with State.lock:
                on_cpu = body.get("options", {}).get("num_gpu") == 0       # CPU-only: takes no VRAM
                if CAPACITY is not None and not on_cpu:
                    gpu = lambda: sum(v for k, v in State.loaded.items() if k not in State.cpu)
                    while any(k not in State.cpu for k in State.loaded) and gpu() + MODELS[model] > CAPACITY:
                        State.loaded.pop(next(k for k in State.loaded if k not in State.cpu))
                if NEWCOMER_LIMIT is not None and not on_cpu:
                    # order-dependent, like the real server (14B loaded first keeps a 7B; a resident 7B is evicted by the 14B):
                    # a newcomer larger than everything resident evicts it all when the weights together exceed the limit
                    others = [k for k in State.loaded if k not in State.cpu]
                    if (others and MODELS[model] > max(MODELS[k] for k in others)
                            and sum(MODELS[k] for k in others) + MODELS[model] > NEWCOMER_LIMIT):
                        for k in others:
                            State.loaded.pop(k)
                State.loaded[model] = MODELS[model]
                if on_cpu:
                    State.cpu.add(model)
        with State.lock:
            State.busy[model] = State.busy.get(model, 0) + 1
        try:
            return self._respond(body, model)
        finally:
            with State.lock:
                State.busy[model] -= 1

    def _respond_chat(self, body, model):
        """/api/chat: with `tools`, the first two turns of an exchange answer with a tool call (tools in order), then plain text."""
        import re
        msgs = body.get("messages") or []
        tok = TOK_BY.get(model, TOK_S)
        n = int(body.get("options", {}).get("num_predict", 32))
        tools = body.get("tools") or []
        used = sum(1 for m in msgs if m.get("role") == "tool")
        if tools and used < 2:
            t = tools[used % len(tools)]["function"]
            first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            words = [w.strip(".,:;'\"") for w in first_user.split()]
            guess = next((w for w in words if re.search(r"\.\w+$", w)), "x")
            args = {k: v.get("default", guess) for k, v in t.get("parameters", {}).get("properties", {}).items()}
            time.sleep(tok * 3)
            return self._send({"model": model, "done": True, "done_reason": "stop", "eval_count": 3,
                               "message": {"role": "assistant", "content": "",
                                           "tool_calls": [{"function": {"name": t["name"], "arguments": args}}]}})
        text = "tok " * n
        if body.get("format") == "json":
            text = json.dumps({"label": "other", "urgency": 1})
        if not body.get("stream", True):
            time.sleep(tok * n)
            return self._send({"model": model, "done": True, "eval_count": n,
                               "message": {"role": "assistant", "content": text}})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def chunk(obj):
            data = (json.dumps(obj) + "\n").encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()
        try:
            for _ in range(n):
                time.sleep(tok)
                chunk({"model": model, "message": {"role": "assistant", "content": "tok "}, "done": False})
            chunk({"model": model, "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
                   "eval_count": n, "eval_duration": int(n * tok * 1e9)})
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _respond_openai(self, body, model):
        """/v1/chat/completions (OpenAI shape): plain text, streamed as server-sent events when asked."""
        tok = TOK_BY.get(model, TOK_S)
        n = int(body.get("max_tokens") or 8)
        if not body.get("stream"):
            time.sleep(tok * n)
            return self._send({"id": "chatcmpl-fake", "object": "chat.completion", "model": model,
                               "choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": "tok " * n}}],
                               "usage": {"prompt_tokens": 3, "completion_tokens": n, "total_tokens": n + 3}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def chunk(raw: bytes):
            self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
            self.wfile.flush()
        try:
            for i in range(n):
                time.sleep(tok)
                d = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": model,
                     "choices": [{"index": 0, "delta": {"content": "tok "}, "finish_reason": None}]}
                chunk(b"data: " + json.dumps(d).encode() + b"\n\n")
            d = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": model,
                 "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            chunk(b"data: " + json.dumps(d).encode() + b"\n\n")
            chunk(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _respond(self, body, model):
        if self.path == "/v1/chat/completions":
            return self._respond_openai(body, model)
        if self.path == "/api/chat" and body.get("messages"):
            return self._respond_chat(body, model)
        if not body.get("prompt"):
            return self._send({"model": model, "response": "", "done": True, "done_reason": "load"})
        tok = TOK_BY.get(model, TOK_S)
        n = int(body.get("options", {}).get("num_predict", 32))
        pe = len(body["prompt"].split())
        if not body.get("stream", True):
            time.sleep(tok * n)
            return self._send({"model": model, "response": "tok " * n, "done": True, "eval_count": n, "prompt_eval_count": pe,
                               "eval_duration": int(n * tok * 1e9)})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def chunk(obj):
            data = (json.dumps(obj) + "\n").encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()
        try:
            for _ in range(n):
                time.sleep(tok)
                chunk({"model": model, "response": "tok ", "done": False})
            chunk({"model": model, "response": "", "done": True, "done_reason": "stop",
                   "eval_count": n, "prompt_eval_count": pe, "eval_duration": int(n * tok * 1e9)})
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


def start(models=None, capacity_mb=None, frac=None, tok_by_model=None, newcomer_limit_mb=None, wait_idle=False, port=0):
    global MODELS, CAPACITY, FRAC, TOK_BY, NEWCOMER_LIMIT, WAIT_IDLE
    WAIT_IDLE = wait_idle
    State.busy.clear()
    FRAC, TOK_BY = dict(frac or {}), dict(tok_by_model or {})
    NEWCOMER_LIMIT = None if newcomer_limit_mb is None else int(newcomer_limit_mb * 1048576)
    if models:
        MODELS = {n: int(mb * 1048576) for n, mb in models.items()}
    CAPACITY = None if capacity_mb is None else int(capacity_mb * 1048576)
    State.loaded.clear()
    State.cpu.clear()
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.allow_reuse_address = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
