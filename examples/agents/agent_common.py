"""Shared helpers for the example agents: one streaming call to an Ollama-compatible server (Ollama itself or the lsched
proxy) that records time-to-first-token and total time, plus a JSONL log line per call. Standard library only."""
import json
import os
import time
import urllib.error
import urllib.request


def log_line(log_dir, agent, rec):
    os.makedirs(log_dir, exist_ok=True)
    rec = {"ts": round(time.time(), 3), "agent": agent, **rec}
    with open(os.path.join(log_dir, agent + ".jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def generate(base_url, model, prompt, cls, client, num_ctx=4096, num_predict=128, keep_alive=None,
             timeout=900, retries=4):
    """POST /api/generate with streaming. Returns {"ttft", "total", "tokens", "text", "error"}, plus load_s, prompt_s,
    decode_s and server_s (Ollama's own load / prompt-evaluation / generation / total times) when the server reports them.
    cls is sent as X-Lsched-Class (interactive | service | background); Ollama itself ignores the header.
    A 503 from the lsched proxy (queued too long) is retried with a back-off, as a real agent should."""
    body = {"model": model, "prompt": prompt, "stream": True,
            "options": {"num_ctx": num_ctx, "num_predict": num_predict}}
    if keep_alive is not None:
        body["keep_alive"] = keep_alive
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json", "X-Lsched-Class": cls, "X-Lsched-Client": client}
    t0 = time.time()
    for attempt in range(retries + 1):
        req = urllib.request.Request(base_url.rstrip("/") + "/api/generate", data=data, headers=headers, method="POST")
        try:
            ttft, tokens, text, srv = None, 0, [], {}
            with urllib.request.urlopen(req, timeout=timeout) as r:
                for line in r:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if obj.get("response"):
                        if ttft is None:
                            ttft = time.time() - t0
                        tokens += 1
                        text.append(obj["response"])
                    if obj.get("done"):
                        tokens = obj.get("eval_count", tokens)
                        for k, name in (("load_duration", "load_s"), ("prompt_eval_duration", "prompt_s"),
                                        ("eval_duration", "decode_s"), ("total_duration", "server_s")):
                            if isinstance(obj.get(k), (int, float)):          # Ollama reports nanoseconds
                                srv[name] = obj[k] / 1e9
                        break
            return {"ttft": ttft, "total": time.time() - t0, "tokens": tokens, "text": "".join(text), "error": None, **srv}
        except urllib.error.HTTPError as e:
            if e.code == 503 and attempt < retries:
                time.sleep(float(e.headers.get("Retry-After", 5)))
                continue
            return {"ttft": None, "total": time.time() - t0, "tokens": 0, "text": "", "error": f"HTTP {e.code}"}
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            return {"ttft": None, "total": time.time() - t0, "tokens": 0, "text": "", "error": str(e)[:120]}
    return {"ttft": None, "total": time.time() - t0, "tokens": 0, "text": "", "error": "retries exhausted"}
