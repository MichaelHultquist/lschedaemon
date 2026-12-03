#!/usr/bin/env python3
"""One agent of the multi-agent workload test (see WORKLOAD.md). The SAME file runs in both arms:
started directly (unmanaged: nobody reads its heartbeats, nobody ever signals it) or as an lsched job.

Roles
  summarizer  background batch: summarise synthetic documents into 3 bullets      -> summaries.jsonl
  reviewer    background batch: critique each summary (score 1-5 + one sentence)  -> reviews.jsonl  (reads summaries.jsonl)
  tagger      background batch (--heavy scenario): one sentence naming the main problem per incident note -> tagger.jsonl
  router      small fast model: classify short support messages into a category
  chat        interactive assistant: answer one user question

Every attempt appends events to <workdir>/events.jsonl: start, first_token, item_done, done, preempted.
Latency is measured from --arrive-ts (the moment the driver launched/submitted the agent) so that time spent
waiting in a queue (Ollama's or lsched's) counts against the agent in BOTH arms.
Batch roles checkpoint after every item and resume after a preemption (exit 75).

Yield behaviour on SIGUSR1 (--yield):
  abort  close the request in flight at once, checkpoint, exit 75; the interrupted item is redone after resume
  item   finish the current item (one short request), checkpoint AFTER it, exit 75: nothing is redone. While
         streaming it reports yield_in_s (tokens left / measured speed) so lsched allows that long instead of the
         fixed grace. Falls back to abort when the item cannot finish in time (or has not started producing yet).
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

from lsched.adapters.ollama import OllamaAdapter, OllamaError
from lsched.client import Agent

p = argparse.ArgumentParser()
p.add_argument("--canned", action="store_true", help="reviewer: review built-in summaries instead of waiting for summaries.jsonl")
p.add_argument("--role", required=True, choices=["summarizer", "reviewer", "tagger", "router", "chat"])
p.add_argument("--model", required=True)
p.add_argument("--label", required=True, help="unique name of this agent instance, e.g. chat-3")
p.add_argument("--workdir", required=True)
p.add_argument("--arrive-ts", type=float, default=None)
p.add_argument("--n", type=int, default=1, help="items to process")
p.add_argument("--item0", type=int, default=0, help="index of the first item (chat/router pick questions by index)")
p.add_argument("--num-predict", type=int, default=128)
p.add_argument("--num-ctx", type=int, default=4096)
p.add_argument("--cpu", action="store_true", help="run the model on the CPU only (num_gpu 0): it takes no VRAM")
p.add_argument("--yield", dest="yield_mode", choices=["abort", "item"], default="abort")
p.add_argument("--url", default=os.environ.get("LSCHED_OLLAMA_URL"))
args = p.parse_args()

W = Path(args.workdir)
W.mkdir(parents=True, exist_ok=True)

# ---- deterministic synthetic content (no downloads, identical in every run) -------------------------
FACTS = [
    "The checkout service started returning HTTP 502 errors after the 14:05 deploy, affecting about {p}% of orders.",
    "Customers in the {r} region reported that invoices showed the wrong tax rate for subscriptions renewed this month.",
    "The nightly export job to the data warehouse took {h} hours instead of the usual 40 minutes and was cancelled twice.",
    "Support received {c} tickets asking for a way to schedule reports, which is not currently possible.",
    "A memory leak in the image resizer caused the worker pool to restart roughly every {m} minutes during peak traffic.",
    "The mobile app's login screen froze for users on older Android versions after the latest SDK upgrade.",
    "Finance asked whether the refund workflow can be automated, since {c} refunds were processed manually last week.",
    "The search index fell behind by about {m} minutes, so newly listed products did not appear for some shoppers.",
    "Several enterprise accounts requested single sign-on with their own identity provider before renewing in the spring.",
    "A misconfigured rate limit blocked the partner API for {m} minutes, and two partners opened urgent tickets.",
]
REGIONS = ["EU-West", "APAC", "US-East", "LATAM", "Nordics"]


def make_doc(i: int) -> str:
    out = []
    for k in range(7):
        f = FACTS[(i * 3 + k * 7) % len(FACTS)]
        out.append(f.format(p=3 + (i + k) % 9, r=REGIONS[(i + k) % len(REGIONS)], h=2 + (i + k) % 5,
                            c=20 + 13 * ((i + k) % 7), m=5 + 7 * ((i + k) % 6)))
    return " ".join(out)


QUESTIONS = [
    "What is the difference between a process and a thread? Keep it practical.",
    "Give me three tips for writing a clear commit message.",
    "How do I decide between a SQL and a NoSQL database for a small project?",
    "Explain what a race condition is with a short example.",
    "What should I check first when a web service suddenly gets slow?",
    "Summarise the pros and cons of microservices in a few sentences.",
    "How does HTTPS keep my data private? Explain simply.",
    "What is idempotency and why does it matter for APIs?",
    "Suggest a simple plan to learn Rust in a month.",
    "What are good habits for code review?",
    "Explain eventual consistency to a new teammate.",
    "How can I tell if a bug is in my code or in a library?",
]
MESSAGES = [
    ("I was charged twice for my subscription this month", "billing"),
    ("The app crashes every time I open the settings page", "bug"),
    ("Could you add a dark mode to the dashboard?", "feature"),
    ("How do I update the credit card on my account?", "billing"),
    ("Export to CSV gives me an empty file", "bug"),
    ("It would be great to schedule reports by email", "feature"),
    ("Where can I find your opening hours?", "other"),
    ("My invoice shows the wrong VAT number", "billing"),
    ("Login fails with a blank screen on Android 9", "bug"),
    ("Please support single sign-on with Okta", "feature"),
    ("Thanks, that solved it!", "other"),
    ("The search results are missing products I added today", "bug"),
]


def prompt_for(role: str, idx: int) -> str:
    if role == "summarizer":
        return f"Summarise the following incident notes in exactly 3 short bullet points.\n\n{make_doc(idx)}\n\nSummary:"
    if role == "tagger":
        return ("Write one sentence of at most 20 words naming the main problem in the incident notes below and the "
                f"team that should look at it.\n\n{make_doc(idx)}\n\nSentence:")
    if role == "reviewer":
        s = SUMMARIES[idx]
        return ("You are a strict reviewer. Rate this summary from 1 to 5 for accuracy and brevity, then give one "
                f"sentence of feedback.\n\nSummary:\n{s}\n\nRating and feedback:")
    if role == "router":
        m = MESSAGES[idx % len(MESSAGES)][0]
        return ("Classify the customer message into exactly one category: billing, bug, feature or other. "
                f"Answer with the single category word only.\n\nMessage: {m}\nCategory:")
    return QUESTIONS[idx % len(QUESTIONS)]


def event(kind: str, **kw) -> None:
    rec = {"label": args.label, "role": args.role, "model": args.model, "event": kind, "ts": time.time(), **kw}
    with open(W / "events.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


a = Agent()
ad = OllamaAdapter(args.url) if args.url else OllamaAdapter.discover()[0]
if ad is None:
    print(f"[{args.label}] cannot find an Ollama server", flush=True)
    sys.exit(2)

SUMMARIES = []
if args.role == "reviewer":
    try:
        if args.canned:
            raise OSError
        rows = [json.loads(l) for l in (W / "summaries.jsonl").read_text().splitlines() if l.strip()]
        SUMMARIES = [r["text"] for r in sorted(rows, key=lambda r: r["idx"])]
    except OSError:
        SUMMARIES = [f"- Incident {i}: " + make_doc(i)[:160].replace("\n", " ") for i in range(args.n)] if args.canned else []
    args.n = min(args.n, len(SUMMARIES))

state = a.load_checkpoint() or {}
done_items = state.get("done", 0)
a.tokens = state.get("tokens", 0)
event("start", arrive_ts=args.arrive_ts, resume_from=done_items, attempt=a.requeues + 1)
a.heartbeat(progress=done_items / max(args.n, 1))
out_path = W / {"summarizer": "summaries.jsonl", "reviewer": "reviews.jsonl", "tagger": "tagger.jsonl"}.get(args.role, f"{args.label}.out")


CUR = [0]                      # index (among this attempt's items) being processed, for progress reports


def run_item(i: int):
    """Stream one completion. Returns (text, eval_count, eval_ns), or None if preempted (request aborted)."""
    resp = ad.open_stream(args.model, prompt_for(args.role, i),
                          {"num_predict": args.num_predict, "num_ctx": args.num_ctx, "temperature": 0,
                           **({"num_gpu": 0} if args.cpu else {})}, "5m")
    lines: "queue.Queue" = queue.Queue()

    def reader():
        try:
            for raw in resp:
                lines.put(raw)
        except Exception as e:          # noqa: BLE001 - includes our own abort
            lines.put(e)
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    text, chunks, first, t_first, draining = [], 0, True, None, False

    def remaining_s():
        """Upper-bound estimate of the seconds this item still needs (None until the speed is known)."""
        if t_first is None or chunks < 3 or time.time() - t_first < 0.05:
            return None
        return max(0, args.num_predict - chunks) / (chunks / (time.time() - t_first))

    a.heartbeat(yield_in_s=None)             # the previous item's "yield now" no longer holds
    while True:
        if a.preempt_requested:
            rem = remaining_s()
            budget = max(a.grace_s, a.drain_max_s - 2.0) - (time.time() - (a.preempt_ts or time.time()))
            if args.yield_mode == "item" and not first and rem is not None and rem <= budget:
                if not draining:
                    draining = True
                    event("drain", item=i, est_remaining_s=round(rem, 2))
            else:
                resp.close()
                return None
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
            resp.close()
            return "".join(text), msg.get("eval_count", 0), msg.get("eval_duration", 0)
        if first:
            first = False
            t_first = time.time()
            event("first_token", item=i)
        text.append(msg.get("response", ""))
        chunks += 1
        a.tokens += 1
        if chunks % 4 == 0:
            a.heartbeat(progress=(CUR[0] + min(chunks / max(args.num_predict, 1), 0.99)) / max(args.n, 1),
                        yield_in_s=remaining_s() if args.yield_mode == "item" else None)


try:
    first_idx = args.item0 if args.role in ("chat", "router") else 0
    for k in range(done_items, args.n):
        i = first_idx + k
        CUR[0] = k
        res = run_item(i)
        if res is None:
            a.save_checkpoint({"done": k, "tokens": a.tokens})
            event("preempted", item=i)
            print(f"[{args.label}] preempted during item {i}; checkpoint saved", flush=True)
            sys.exit(a.EXIT_PREEMPTED)
        text, ev, ns = res
        with open(out_path, "a") as f:
            f.write(json.dumps({"idx": i, "text": text.strip()}) + "\n")
        event("item_done", item=i, eval_count=ev, eval_ns=ns)
        a.heartbeat(progress=(k + 1) / max(args.n, 1), yield_in_s=0.0 if args.yield_mode == "item" else None)
        a.save_checkpoint({"done": k + 1, "tokens": a.tokens})
        if args.yield_mode == "item" and a.preempt_requested and k + 1 < args.n:
            event("yielded", item=i)
            print(f"[{args.label}] yielded after item {i}; checkpoint saved", flush=True)
            sys.exit(a.EXIT_PREEMPTED)
except OllamaError as e:
    event("error", error=str(e)[:200])
    print(f"[{args.label}] OLLAMA ERROR: {e}", flush=True)
    sys.exit(3)
event("done")
print(f"[{args.label}] done", flush=True)
