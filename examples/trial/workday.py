#!/usr/bin/env python3
"""A small "working day" of real agents for the lsched trial. Standard library only (Python 3.10 is fine).

Unlike examples/agents/desk.py (a load generator) these are agents that DO something with a tool loop:
  triage    service      llama3.2:1b   reads tickets dropped in inbox/, labels them (JSON), files them under triaged/<label>/
  analyst   background   qwen2.5:7b    chat + tools (list_files, read_file, write_note): studies a file, writes notes/<name>.md
  reviewer  background   qwen2.5:7b    chat + tools: reviews a Python file, writes reviews/<name>.md
  feeder    (no model)                 drops a synthetic ticket in inbox/ every few seconds so triage has work
  chat      interactive  qwen2.5:14b   OPTIONAL scripted user (off by default: YOU are the interactive user, through
                                       `ollama run` or a chat UI pointed at the proxy)
All of them call Ollama's /api/chat through the lsched proxy and send X-Lsched-Class and X-Lsched-Client.

    python3 workday.py workday.json --root ~/lsched-trial --out ~/lsched-trial/runs/day1          # until Ctrl-C / SIGTERM
    python3 workday.py workday.json --root ~/lsched-trial --out OUT --duration 3600               # one hour
    python3 workday.py summarise OUT                                                              # table from the logs
"""
import argparse
import json
import os
import random
import re
import shutil
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROLES = {"triage", "analyst", "reviewer", "feeder", "chat"}
TOPICS = ["invoice mismatch on order {n}", "VPN drops every hour, ticket {n}", "please reset my password (case {n})",
          "the dashboard is slow since Tuesday, ref {n}", "request: add dark mode, item {n}", "URGENT: server down, incident {n}",
          "how do I export last month's report? ({n})", "thanks, that fixed it (case {n})"]
QUESTIONS = ["What is a good way to name variables in a long Python function?", "Explain what a mutex is in two sentences.",
             "Give me three test ideas for a function that parses dates.", "What does SQLite's WAL mode do?",
             "Summarise the difference between a process and a thread.", "Why might a cache make a program slower?"]
TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description": "List the files you may read (relative paths).",
                                      "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read the first part of one file.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                     "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_note", "description": "Save your finished note (markdown).",
                                      "parameters": {"type": "object", "properties": {"title": {"type": "string"},
                                                                                       "text": {"type": "string"}},
                                                     "required": ["title", "text"]}}}]


def log(out, agent, rec):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, agent + ".jsonl"), "a") as f:
        f.write(json.dumps({"ts": round(time.time(), 3), "agent": agent, **rec}) + "\n")


def chat(base, model, messages, cls, client, tools=None, fmt=None, num_predict=256, num_ctx=4096, stream=False,
         timeout=900, retries=4):
    """One /api/chat call. Returns a dict: message, ttft, total, tokens, error, lsched_wait_s, lsched_cold."""
    body = {"model": model, "messages": messages, "stream": stream, "options": {"num_ctx": num_ctx, "num_predict": num_predict}}
    if tools:
        body["tools"] = tools
    if fmt:
        body["format"] = fmt
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json", "X-Lsched-Class": cls, "X-Lsched-Client": client}
    t0 = time.time()
    res = {"message": {"role": "assistant", "content": ""}, "ttft": None, "total": None, "tokens": 0, "error": None}
    for attempt in range(retries + 1):
        req = urllib.request.Request(base.rstrip("/") + "/api/chat", data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                res["lsched_wait_s"] = float(r.headers.get("X-Lsched-Wait", "nan"))
                res["lsched_cold"] = r.headers.get("X-Lsched-Cold") == "1"
                if stream:
                    parts = []
                    for line in r:
                        if not line.strip():
                            continue
                        o = json.loads(line)
                        c = (o.get("message") or {}).get("content")
                        if c:
                            if res["ttft"] is None:
                                res["ttft"] = time.time() - t0
                            parts.append(c)
                        if o.get("done"):
                            res["tokens"] = o.get("eval_count", len(parts))
                            break
                    res["message"] = {"role": "assistant", "content": "".join(parts)}
                else:
                    o = json.loads(r.read())
                    res["message"] = o.get("message") or res["message"]
                    res["tokens"] = o.get("eval_count", 0)
                    res["ttft"] = time.time() - t0
            res["total"] = time.time() - t0
            return res
        except urllib.error.HTTPError as e:
            if e.code == 503 and attempt < retries:
                time.sleep(float(e.headers.get("Retry-After", 5)))
                continue
            res["error"] = f"HTTP {e.code}"
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError) as e:
            res["error"] = str(e)[:120]
            break
    res["total"] = time.time() - t0
    return res


class Workday:
    def __init__(self, cfg, base, root, out, duration, stop=None):
        self.cfg, self.base, self.root, self.out = cfg, base, Path(root), out
        self.duration = duration
        self.stop = stop or threading.Event()
        self.num_ctx = int(cfg.get("num_ctx", 4096))
        self.agents = [a for a in cfg["agents"] if a.get("enabled", True)]
        names = [a["name"] for a in self.agents]
        if len(set(names)) != len(names):
            sys.exit("agent names must be unique")
        for a in self.agents:
            if a.get("role") not in ROLES:
                sys.exit(f"agent {a.get('name')}: role must be one of {sorted(ROLES)}")
            if a["role"] != "feeder" and not a.get("model"):
                sys.exit(f"agent {a['name']}: needs a model")
            if a["role"] != "feeder" and a.get("class") not in ("interactive", "service", "background"):
                sys.exit(f"agent {a['name']}: class must be interactive, service or background")
        self.docs = self.root / "docs"
        for d in ("inbox", "triaged", "notes", "reviews", "docs"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        if not self.files() and any(a["role"] in ("analyst", "reviewer") for a in self.agents):
            print(f"warning: {self.docs} has no .py/.md/.txt files, so the analyst and reviewer will sit idle; "
                  f"copy some files there", flush=True)
        self.inflight = {}                      # agent -> (t0, what): a call in progress when the run ends is recorded
        self.lock = threading.Lock()
        self.rnd = {a["name"]: random.Random(hash(a["name"]) & 0xffff) for a in self.agents}

    # -- helpers --------------------------------------------------------------------------------------------------
    def sleep(self, s):
        self.stop.wait(max(0.0, s))

    def files(self, pattern=("*.py", "*.md", "*.txt")):
        out = []
        for pat in pattern:
            out += [p for p in self.docs.rglob(pat) if p.is_file() and not any(x.startswith(".") for x in p.relative_to(self.docs).parts)]
        return sorted(set(out))

    def call(self, a, messages, what, **kw):
        with self.lock:
            self.inflight[a["name"]] = (time.time(), what)
        try:
            r = chat(self.base, a["model"], messages, a["class"], "workday-" + a["name"], num_ctx=self.num_ctx,
                     num_predict=a.get("num_predict", 256), **kw)
        finally:
            with self.lock:
                self.inflight.pop(a["name"], None)
        log(self.out, a["name"], {"what": what, "class": a["class"], "model": a["model"], "ttft": r["ttft"],
                                  "total": r["total"], "tokens": r["tokens"], "error": r["error"],
                                  "lsched_wait_s": r.get("lsched_wait_s"), "lsched_cold": r.get("lsched_cold")})
        return r

    def run_tool(self, name, args, folder="notes"):
        try:
            if name == "list_files":
                return "\n".join(str(p.relative_to(self.docs)) for p in self.files()[:40]) or "(no files)"
            if name == "read_file":
                p = (self.docs / str(args.get("path", ""))).resolve()
                if self.docs.resolve() not in p.parents or not p.is_file():
                    return "error: no such file"
                return p.read_text(errors="replace")[:3000]
            if name == "write_note":
                title = re.sub(r"[^A-Za-z0-9._-]+", "-", str(args.get("title", "note")))[:60].strip("-") or "note"
                return "saved " + self._save(folder, title, str(args.get("text", "")))
        except Exception as e:                 # a tool must never crash the agent: the model sees the error instead
            return f"error: {e}"
        return f"error: unknown tool {name}"

    def _save(self, folder, title, text):
        p = self.root / folder / f"{int(time.time())}-{title}.md"
        p.write_text(text)
        return p.name

    # -- agents ---------------------------------------------------------------------------------------------------
    def feeder(self, a):
        n = 0
        while not self.stop.is_set():
            n += 1
            r = self.rnd[a["name"]]
            (self.root / "inbox" / f"t{int(time.time())}-{n}.txt").write_text(r.choice(TOPICS).format(n=r.randint(100, 999)))
            self.sleep(a.get("every_s", 20) * r.uniform(0.7, 1.3))

    def triage(self, a):
        while not self.stop.is_set():
            todo = sorted((self.root / "inbox").glob("*.txt"))
            if not todo:
                self.sleep(2)
                continue
            f = todo[0]
            text = f.read_text()[:500]
            msgs = [{"role": "system", "content": 'Label the support ticket. Reply as JSON: {"label": "billing|access|bug|feature|other", "urgency": 1-3}.'},
                    {"role": "user", "content": text}]
            r = self.call(a, msgs, "label", fmt="json")
            label = "unlabelled"
            if not r["error"]:
                try:
                    label = re.sub(r"[^a-z]", "", str(json.loads(r["message"]["content"]).get("label", "other")).lower()) or "other"
                except (ValueError, AttributeError):
                    label = "unparsed"
            dest = self.root / "triaged" / label
            dest.mkdir(exist_ok=True)
            shutil.move(str(f), str(dest / f.name))
            if r["error"]:
                self.sleep(5)

    def tool_agent(self, a, task, folder):
        """One pass of a tool-using agent: up to 5 model calls; the answer (or the last text) is saved to `folder`."""
        files = self.files(("*.py",) if a["role"] == "reviewer" else ("*.py", "*.md", "*.txt"))
        if not files:
            return None
        i = a.setdefault("_i", 0)
        a["_i"] = i + 1
        target = files[i % len(files)].relative_to(self.docs)
        msgs = [{"role": "system", "content": task + " Use the tools; finish by calling write_note."},
                {"role": "user", "content": f"Work on {target}"}]
        wrote = False
        last = ""
        for _ in range(5):
            if self.stop.is_set():
                break
            r = self.call(a, msgs, f"{a['role']}:{target}", tools=TOOLS)
            if r["error"]:
                return None
            m = r["message"]
            msgs.append({"role": "assistant", "content": m.get("content", ""), **({"tool_calls": m["tool_calls"]} if m.get("tool_calls") else {})})
            last = m.get("content", "") or last
            if not m.get("tool_calls"):
                break
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                out = self.run_tool(fn.get("name", ""), fn.get("arguments") or {}, folder)
                wrote = wrote or fn.get("name") == "write_note"
                msgs.append({"role": "tool", "content": out})
            if wrote:
                break
        if not wrote and last:
            self._save(folder, str(target).replace("/", "_"), last)       # the model answered in text instead of a note
        return target

    def analyst(self, a):
        self.sleep(a.get("start_delay", 0))
        while not self.stop.is_set():
            if self.tool_agent(a, "You are a careful analyst. Read the file, then write a short note: purpose, key parts, one risk.", "notes") is None:
                self.sleep(10)
            self.sleep(a.get("every_s", 5))

    def reviewer(self, a):
        self.sleep(a.get("start_delay", 0))
        while not self.stop.is_set():
            if self.tool_agent(a, "You are a code reviewer. Read the file, then write a short review: bugs, unclear code, tests missing.", "reviews") is None:
                self.sleep(10)
            self.sleep(a.get("every_s", 5))

    def chat_user(self, a):
        """A scripted person: asks, reads the answer (streamed), thinks, asks again; keeps a short history."""
        self.sleep(a.get("start_delay", 0))
        r = self.rnd[a["name"]]
        hist = []
        while not self.stop.is_set():
            q = r.choice(QUESTIONS)
            hist = hist[-6:] + [{"role": "user", "content": q}]
            res = self.call(a, hist, "ask", stream=True)
            hist.append({"role": "assistant", "content": res["message"].get("content", "")})
            self.sleep(a.get("every_s", 60) * r.uniform(0.7, 1.3))

    def _guard(self, fn, a):
        """An agent that hits a bug logs it and restarts after a pause; a day-long run must not lose an agent silently."""
        while not self.stop.is_set():
            try:
                return fn(a)
            except Exception as e:
                log(self.out, a["name"], {"what": "agent-crash", "class": a.get("class"), "model": a.get("model"), "ttft": None,
                                          "total": None, "tokens": 0, "error": f"{type(e).__name__}: {e}"[:200]})
                self.sleep(10)

    # -- run ------------------------------------------------------------------------------------------------------
    def run(self, grace=20.0):
        threads = []
        for a in self.agents:
            fn = {"feeder": self.feeder, "triage": self.triage, "analyst": self.analyst, "reviewer": self.reviewer,
                  "chat": self.chat_user}[a["role"]]
            t = threading.Thread(target=self._guard, args=(fn, a), daemon=True, name=a["name"])
            t.start()
            threads.append(t)
        t0 = time.time()
        while not self.stop.is_set() and (not self.duration or time.time() - t0 < self.duration):
            self.stop.wait(1.0)
        self.stop.set()
        end = time.time() + grace
        for t in threads:
            t.join(max(0.0, end - time.time()))
        with self.lock:                                  # calls still running now are recorded, not hidden
            for name, (ts, what) in self.inflight.items():
                a = next(x for x in self.agents if x["name"] == name)
                log(self.out, name, {"what": what, "class": a.get("class"), "model": a.get("model"), "ttft": None,
                                     "total": time.time() - ts, "tokens": 0, "error": f"unfinished after {time.time() - ts:.0f} s",
                                     "lsched_wait_s": None, "lsched_cold": None})


def _pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p / 100 * len(v)))] if v else None


def summarise(out):
    res = {}
    for f in sorted(Path(out).glob("*.jsonl")):
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        if not rows:
            continue
        ok = [r for r in rows if not r.get("error")]
        tt = [r["ttft"] for r in ok if r.get("ttft") is not None]
        to = [r["total"] for r in ok if r.get("total") is not None]
        wt = [r["lsched_wait_s"] for r in ok if isinstance(r.get("lsched_wait_s"), (int, float)) and r["lsched_wait_s"] == r["lsched_wait_s"]]
        res[rows[0]["agent"]] = {
            "class": rows[0].get("class"), "model": rows[0].get("model"), "calls": len(rows), "errors": len(rows) - len(ok),
            "cold": sum(1 for r in ok if r.get("lsched_cold")),
            "ttft_median_s": _pct(tt, 50), "ttft_p90_s": _pct(tt, 90), "ttft_max_s": max(tt) if tt else None,
            "total_median_s": _pct(to, 50), "total_p90_s": _pct(to, 90),
            "lsched_wait_median_s": _pct(wt, 50), "lsched_wait_max_s": max(wt) if wt else None}
    return res


def print_table(res):
    f = lambda x: "-" if x is None else f"{x:.1f}"
    print(f"{'agent':10} {'class':12} {'calls':>6} {'err':>4} {'cold':>5} {'ttft med':>9} {'ttft p90':>9} {'ttft max':>9} {'total med':>10} {'wait max':>9}")
    for n, s in res.items():
        print(f"{n:10} {str(s['class']):12} {s['calls']:6d} {s['errors']:4d} {s['cold']:5d} {f(s['ttft_median_s']):>9} "
              f"{f(s['ttft_p90_s']):>9} {f(s['ttft_max_s']):>9} {f(s['total_median_s']):>10} {f(s['lsched_wait_max_s']):>9}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="workday JSON, or the word 'summarise' followed by a run folder")
    ap.add_argument("out_dir", nargs="?", help="with 'summarise': the run folder")
    ap.add_argument("--root", default=os.path.expanduser("~/lsched-trial"), help="working folder (inbox/, docs/, notes/, reviews/)")
    ap.add_argument("--out", help="folder for logs and summary.json (use a new one per run)")
    ap.add_argument("--base-url", help="override the base_url in the config")
    ap.add_argument("--duration", type=float, help="seconds; 0 = until Ctrl-C / SIGTERM (default: the config's duration_s)")
    ap.add_argument("--grace", type=float, default=20.0)
    a = ap.parse_args(argv)
    if a.config == "summarise":
        res = summarise(a.out_dir or ".")
        print_table(res)
        return 0
    cfg = json.loads(Path(a.config).read_text())
    out = a.out or os.path.join(a.root, "runs", time.strftime("%m%d-%H%M"))
    if list(Path(out).glob("*.jsonl")):
        sys.exit(f"{out} already has logs; use a new --out folder per run")
    base = a.base_url or cfg.get("base_url", "http://127.0.0.1:11435")
    duration = cfg.get("duration_s", 0) if a.duration is None else a.duration
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    wd = Workday(cfg, base, a.root, out, duration, stop)
    print(f"workday: {len(wd.agents)} agents -> {base}, root {a.root}, logs {out}; "
          f"{'Ctrl-C to stop' if not duration else f'{duration:.0f} s'}", flush=True)
    wd.run(a.grace)
    res = summarise(out)
    r = Path(a.root)
    outputs = {"tickets_triaged": sum(1 for _ in (r / "triaged").rglob("*.txt")), "tickets_waiting": sum(1 for _ in (r / "inbox").glob("*.txt")),
               "notes": sum(1 for _ in (r / "notes").glob("*.md")), "reviews": sum(1 for _ in (r / "reviews").glob("*.md"))}
    Path(out, "summary.json").write_text(json.dumps({**res, "outputs": outputs}, indent=2))
    print_table(res)
    print("outputs:", outputs)
    print(f"wrote {out}/summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
