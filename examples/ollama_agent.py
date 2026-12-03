#!/usr/bin/env python3
"""An agent that does real work against an Ollama server.

  * counts REAL tokens (Ollama's prompt_eval_count + eval_count) for budgets
  * streams, so the scheduler sees progress while a long answer is generated
  * honours preemption: aborts the in-flight request (Ollama stops generating
    when the connection closes), checkpoints the prompt index, exits 75
  * resumes from its checkpoint after being requeued

Server URL: --url, else $LSCHED_OLLAMA_URL, else auto-discovery.
"""
import argparse
import json
import os
import queue
import sys
import threading
import time

from lsched.adapters.ollama import OllamaAdapter, OllamaError
from lsched.client import Agent

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--prompts", type=int, default=3)
p.add_argument("--num-predict", type=int, default=64)
p.add_argument("--num-ctx", type=int, default=4096)
p.add_argument("--keep-alive", default="5m")
p.add_argument("--url", default=os.environ.get("LSCHED_OLLAMA_URL"))
args = p.parse_args()

TOPICS = ["the water cycle", "binary search", "the French Revolution", "photosynthesis",
          "how vaccines work", "the TCP handshake", "plate tectonics", "supply and demand"]

a = Agent()
tag = f"[job {a.job_id} attempt {a.requeues + 1}]"
ad = OllamaAdapter(args.url) if args.url else OllamaAdapter.discover()[0]
if ad is None:
    print(f"{tag} cannot find an Ollama server", flush=True)
    sys.exit(2)

state = a.load_checkpoint() or {}
start = state.get("prompt", 0)
a.tokens = state.get("tokens", 0)
print(f"{tag} model={args.model} resume_prompt={start}/{args.prompts} server={ad.base}", flush=True)
a.heartbeat(progress=start / args.prompts)


def run_prompt(i: int) -> bool:
    """Stream one completion. Returns False if preempted (request aborted)."""
    prompt = f"Explain {TOPICS[i % len(TOPICS)]} in detail for a curious teenager."
    resp = ad.open_stream(args.model, prompt,
                          {"num_predict": args.num_predict, "num_ctx": args.num_ctx, "temperature": 0},
                          args.keep_alive)
    lines: "queue.Queue" = queue.Queue()

    def reader():
        try:
            for raw in resp:
                lines.put(raw)
        except Exception as e:          # noqa: BLE001 - includes our own abort
            lines.put(e)
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    base, chunks = a.tokens, 0
    first = True
    while True:
        if a.preempt_requested:
            resp.close()                 # Ollama notices the closed connection and stops
            return False
        try:
            item = lines.get(timeout=0.2)
        except queue.Empty:
            continue
        if item is None:
            raise OllamaError("stream ended without a final message")
        if isinstance(item, Exception):
            raise item
        msg = json.loads(item)
        if msg.get("error"):
            raise OllamaError(msg["error"])
        if msg.get("done"):
            pe, ev = msg.get("prompt_eval_count", 0), msg.get("eval_count", 0)
            a.tokens = base + pe + ev          # exact, replaces the running estimate
            print(f"OLLAMA_TOKENS prompt={pe} eval={ev} eval_ns={msg.get('eval_duration', 0)}", flush=True)
            resp.close()
            return True
        if first:
            first = False
            print(f"FIRST_TOKEN {time.time():.3f}", flush=True)      # for latency measurements
        chunks += 1                              # ~1 token per streamed chunk
        a.tokens = base + chunks
        if chunks % 4 == 0:
            # progress INSIDE the prompt, so the scheduler sees a steady rate soon after the model has
            # loaded (one update per prompt would fold the one-time load into the measured speed)
            a.heartbeat(progress=(i + min(chunks / max(args.num_predict, 1), 0.99)) / args.prompts)


try:
    for i in range(start, args.prompts):
        if not run_prompt(i):
            a.save_checkpoint({"prompt": i, "tokens": a.tokens})
            print(f"{tag} preempted during prompt {i}; checkpoint saved", flush=True)
            sys.exit(a.EXIT_PREEMPTED)
        a.heartbeat(progress=(i + 1) / args.prompts)
        a.save_checkpoint({"prompt": i + 1, "tokens": a.tokens})
except OllamaError as e:
    print(f"{tag} OLLAMA ERROR: {e}", flush=True)
    sys.exit(3)
print(f"{tag} done tokens={a.tokens}", flush=True)
