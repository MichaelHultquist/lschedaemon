"""A multi-agent "docs desk": five cooperating agents doing real work on a folder of files, for testing lsched.

Unlike run_agents.py (independent loops with canned prompts), here the agents depend on each other, as real ones do:

  ingest     reads the next chunk of a file from the corpus and summarises it.                 background  (batch, long calls)
  router     labels each finished summary (code/docs/config/tests/other) and every user         service     (small, bursty:
             message before the assistant sees it.                                                          driven by the others)
  tagger     gives each routed item three keywords.                                             background
  reviewer   reads the Python chunks and names the likeliest bug or risk (optional).            background  (can share the chat model)
  assistant  a person asking questions about the corpus every ~40 s, answered with the          interactive (you wait on it)
             notes the pipeline has produced so far. Add more assistants (different "name") for
             several people at once: see desk.2users.json.

Data flows ingest -> router -> tagger / reviewer, so batch pressure rises and falls with throughput, the router is hit in
bursts, and the assistant's prompt grows with the pipeline's output. The ingest agent stops when too much work is queued
(`max_backlog`), like a real worker with backpressure. The corpus is any folder (default: this project); no setup needed.

  python3 desk.py desk.json --out runs/desk-lsched                                    # through the lsched proxy
  python3 desk.py desk.json --base-url http://127.0.0.1:11434 --out runs/desk-direct  # plain Ollama, for comparison
  python3 desk.py desk.json --corpus ~/notes --duration 600

Output: <out>/<agent>.jsonl per agent (same format as run_agents.py), <out>/summary.json (the per-agent table plus a
"pipeline" block with items finished and end-to-end latency), and the table on screen. Calls still in flight when the run ends
(plus a grace period) are recorded as errors "unfinished after N s", so a stalled call shows up instead of vanishing.
"""
import argparse
import itertools
import json
import os
import queue
import random
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from agent_common import generate, log_line          # noqa: E402
from run_agents import q, render, summarise          # noqa: E402

EXTS = {".py", ".md", ".txt", ".rst", ".toml", ".json", ".yaml", ".yml", ".ini", ".cfg", ".sh", ".service",
        ".js", ".ts", ".go", ".rs", ".c", ".h", ".java", ".html"}
SKIP_DIRS = {"__pycache__", "node_modules", "runs", "agent_logs", "venv", "dist", "build"}
ROLES = {"ingest", "router", "tagger", "reviewer", "assistant"}
REQUIRED = {"ingest", "router", "tagger", "assistant"}
QUESTIONS = [
    "What does the code or text in {file} do, in plain terms?",
    "What should I check before changing {file}?",
    "Is there anything in {file} that looks fragile or easy to get wrong?",
    "How would you explain {file} to someone new to this project?",
    "What would you test first in {file}?",
]


def chunk_text(text, n):
    """Split on line boundaries into pieces of at most about n characters."""
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        if len(cur) + len(line) > n and cur.strip():
            out.append(cur)
            cur = ""
        cur += line[:n]
    if cur.strip():
        out.append(cur)
    return out


def load_corpus(root, chunk_chars=1200, max_file_bytes=100_000, seed=1):
    """Chunks of every text-like file under root, shuffled (fixed seed) so each pass mixes code and docs."""
    items = []
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(fns):
            if os.path.splitext(fn)[1].lower() not in EXTS:
                continue
            p = os.path.join(dp, fn)
            try:
                if os.path.getsize(p) > max_file_bytes:
                    continue
                with open(p, encoding="utf-8", errors="replace") as f:
                    text = f.read()
            except OSError:
                continue
            rel = os.path.relpath(p, root)
            for i, c in enumerate(chunk_text(text, chunk_chars)):
                items.append({"file": rel, "part": i + 1, "text": c})
    random.Random(seed).shuffle(items)
    return items


class Desk:
    def __init__(self, cfg, base_url, duration, out, corpus_items, seed=1, grace=120.0):
        roles = [a["role"] for a in cfg["agents"]]
        bad = [r for r in roles if r not in ROLES]
        if bad:
            raise SystemExit(f"unknown role(s) {bad}; use {sorted(ROLES)}")
        missing = REQUIRED - set(roles)
        if missing:
            raise SystemExit(f"config needs these roles too: {sorted(missing)}")
        names = [a["name"] for a in cfg["agents"]]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise SystemExit(f"agent names must be unique (each writes its own log): {dup}")
        self.agents = {a["name"]: a for a in cfg["agents"]}              # several agents may share a role (two chat users)
        self.by_role = {}
        for a in cfg["agents"]:
            self.by_role.setdefault(a["role"], a)
        self.base, self.num_ctx, self.out = base_url, cfg.get("num_ctx", 4096), out
        self.end = time.time() + duration
        self.grace = grace
        self.items = itertools.cycle(corpus_items)
        self.rnds = {n: random.Random(seed * 1000 + i) for i, n in enumerate(names)}   # one per agent: no shared state
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.closed = False
        self.route_q, self.tag_q, self.review_q = queue.Queue(), queue.Queue(), queue.Queue()
        self.summaries, self.done = [], []
        self.reviewed = self.answered = 0
        self.counts, self.inflight = {}, {}

    # ---- one model call, logged in the same format as agents.py ----
    def call(self, ag, prompt, num_predict):
        name, key, t0 = ag["name"], threading.get_ident(), time.time()
        self.inflight[key] = (ag, t0)
        r = generate(self.base, ag["model"], prompt, ag["class"], name, self.num_ctx, num_predict, ag.get("keep_alive"))
        self.inflight.pop(key, None)
        with self.lock:
            if self.closed:
                return r
            n = self.counts[name] = self.counts.get(name, 0) + 1
            log_line(self.out, name, {"kind": ag["role"], "cls": ag["class"], "model": ag["model"], "n": n,
                                      **{k: (round(v, 3) if isinstance(v, float) else v)
                                         for k, v in r.items() if k != "text"}})
        return r

    # ---- the agents: each method does one unit of work ----
    def _ingest(self, ag):
        if self.route_q.qsize() + self.tag_q.qsize() >= ag.get("max_backlog", 6):
            self.stop.wait(1)                                  # backpressure: downstream is behind
            return
        it, t_start = next(self.items), time.time()
        r = self.call(ag, f"Summarise this excerpt of {it['file']} in three sentences.\n\n{it['text']}",
                      ag.get("num_predict", 120))
        if r["error"]:
            self.stop.wait(2)
            return
        rec = {**it, "summary": r["text"].strip(), "t_start": t_start}
        with self.lock:
            self.summaries.append(rec)
        self.route_q.put(rec)

    def _router(self, ag):
        try:
            rec = self.route_q.get(timeout=1)
        except queue.Empty:
            return
        r = self.call(ag, "Classify this item as one of: code, docs, config, tests, other. Answer with the label only.\n"
                          f"File: {rec['file']}\nSummary: {rec['summary'][:400]}", ag.get("num_predict", 6))
        rec["label"] = (r["text"].strip().lower()[:20] or None) if not r["error"] else None
        self.tag_q.put(rec)                                    # an item is passed on even if labelling failed
        if "reviewer" in self.by_role and rec["file"].endswith(".py"):
            self.review_q.put(rec)

    def _tagger(self, ag):
        try:
            rec = self.tag_q.get(timeout=1)
        except queue.Empty:
            return
        r = self.call(ag, "Give exactly three short keywords for this text, comma separated, nothing else.\n\n"
                          + rec["summary"], ag.get("num_predict", 24))
        rec["tags"], rec["t_done"] = (r["text"].strip() if not r["error"] else None), time.time()
        with self.lock:
            self.done.append(rec)

    def _reviewer(self, ag):
        try:
            rec = self.review_q.get(timeout=1)
        except queue.Empty:
            return
        r = self.call(ag, "Review this code. Name the single most likely bug or risk in two sentences.\n\n" + rec["text"],
                      ag.get("num_predict", 100))
        if not r["error"]:
            with self.lock:
                self.reviewed += 1

    def _assistant(self, ag):
        rnd = self.rnds[ag["name"]]
        with self.lock:
            pool = list(self.summaries)
        if pool:
            rec = rnd.choice(pool)
            same = [s for s in pool if s["file"] == rec["file"] and s is not rec][:2]
            notes = "\n".join(f"- {s['file']}: {s['summary']}" for s in [rec] + same)[:1800]
            question = rnd.choice(QUESTIONS).format(file=rec["file"])
            prompt = f"Notes from earlier analysis:\n{notes}\n\nQuestion: {question}"
        else:
            question = "What kinds of files are in this project and where should I start reading?"
            prompt = "Question: " + question
        rt = self.by_role["router"]                            # the message goes through the router first, as a front end would
        self.call(rt, "Classify this message as one of: code, docs, config, tests, other. Answer with the label only.\n"
                      "Message: " + question, rt.get("num_predict", 6))
        r = self.call(ag, prompt, ag.get("num_predict", 120))
        if not r["error"]:
            with self.lock:
                self.answered += 1
        self.stop.wait(ag.get("every_s", 40) * rnd.uniform(0.8, 1.2))        # the person reads the answer

    def _loop(self, ag):
        fn = getattr(self, "_" + ag["role"])
        self.stop.wait(ag.get("start_delay", 0))
        while not self.stop.is_set() and time.time() < self.end:
            try:
                fn(ag)
            except Exception as e:                             # one bad unit of work must not kill the agent
                print(f"[{ag['name']}] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                self.stop.wait(2)

    def run(self):
        threads = [threading.Thread(target=self._loop, args=(ag,), daemon=True, name=ag["name"])
                   for ag in self.agents.values()]
        for t in threads:
            t.start()
        try:
            deadline = self.end + self.grace
            for t in threads:
                t.join(max(0.0, deadline - time.time()))
        except KeyboardInterrupt:
            print("interrupted; summarising what finished", flush=True)
        self.stop.set()
        with self.lock:                                        # anything still waiting is a finding, not a gap
            self.closed = True
            now = time.time()
            for ag, t0 in list(self.inflight.values()):
                log_line(self.out, ag["name"], {"kind": ag["role"], "cls": ag["class"], "model": ag["model"], "n": -1,
                                                "ttft": None, "total": round(now - t0, 3), "tokens": 0,
                                                "error": f"unfinished after {now - t0:.0f}s"})

    def pipeline(self):
        e2e = [r["t_done"] - r["t_start"] for r in self.done]
        res = {"ingested": len(self.summaries), "tagged": len(self.done), "reviewed": self.reviewed,
               "questions_answered": self.answered}
        if e2e:
            res.update(e2e_median_s=round(statistics.median(e2e), 1), e2e_p90_s=round(q(e2e, .9), 1),
                       e2e_max_s=round(max(e2e), 1))
        return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--base-url", help="override base_url from the file (http://127.0.0.1:11434 = plain Ollama)")
    ap.add_argument("--duration", type=float, help="override duration_s (seconds)")
    ap.add_argument("--corpus", help="folder to work on (default: the config's corpus, else this project)")
    ap.add_argument("--chunk-chars", type=int, default=1200)
    ap.add_argument("--out", default=None, help="log + summary directory (default: runs/<timestamp>)")
    ap.add_argument("--grace", type=float, default=120.0, help="seconds to wait after the end for calls in flight")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    base = a.base_url or cfg.get("base_url", "http://127.0.0.1:11435")
    dur = a.duration or cfg.get("duration_s", 900)
    corpus = os.path.expanduser(a.corpus or cfg.get("corpus") or os.path.join(HERE, "..", ".."))
    items = load_corpus(corpus, a.chunk_chars, seed=a.seed)
    if not items:
        raise SystemExit(f"no readable text files under {corpus}")
    out = a.out or os.path.join("runs", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    for fn in os.listdir(out):                                 # logs are appended to: a reused folder would mix two runs
        if fn.endswith(".jsonl"):
            os.rename(os.path.join(out, fn), os.path.join(out, fn + ".old"))
    print(f"desk -> {base} for {dur:.0f}s, {len(items)} chunks from {os.path.abspath(corpus)}, logs in {out}", flush=True)
    desk = Desk(cfg, base, dur, out, items, a.seed, a.grace)
    desk.run()
    res = summarise(out)
    print(render(res))
    pipe = desk.pipeline()
    print("pipeline: " + ", ".join(f"{k}={v}" for k, v in pipe.items()))
    unfinished = sum(1 for s in res.values() if s["errors"])
    if unfinished:
        print("note: some calls errored or were still unfinished at the end; see the err column")
    json.dump({**res, "pipeline": pipe}, open(os.path.join(out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
