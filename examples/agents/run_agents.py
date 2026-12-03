"""Start the example agents together for `duration_s`, then print a latency summary per agent.

  python3 run_agents.py agents.example.json                      # through the lsched proxy (base_url in the file)
  python3 run_agents.py agents.example.json --base-url http://127.0.0.1:11434 --out runs/direct   # plain Ollama, for comparison

Each agent writes <out>/<name>.jsonl (one line per call: ttft, total, tokens, error). The summary is also written to
<out>/summary.json. Time to first token (TTFT) is what an interactive user feels; for batch agents total time matters.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else None


def summarise(out_dir):
    res = {}
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith(".jsonl"):
            continue
        rows = [json.loads(line) for line in open(os.path.join(out_dir, fn)) if line.strip()]
        if not rows:
            continue
        ok = [r for r in rows if not r.get("error")]
        tt = [r["ttft"] for r in ok if r.get("ttft") is not None]
        tot = [r["total"] for r in ok]
        srv = [r for r in ok if r.get("prompt_s") is not None and r.get("ttft") is not None]
        extra = {}
        if srv:                                       # where the first-token time went, from Ollama's own numbers
            waited = [max(0.0, r["ttft"] - r.get("load_s", 0.0) - r["prompt_s"]) for r in srv]
            extra = {"server": {"load_max_s": round(max(r.get("load_s", 0.0) for r in srv), 2),
                                "prompt_median_s": round(statistics.median(r["prompt_s"] for r in srv), 2),
                                "prompt_max_s": round(max(r["prompt_s"] for r in srv), 2),
                                "other_median_s": round(statistics.median(waited), 2),
                                "other_p90_s": round(q(waited, .9), 2), "other_max_s": round(max(waited), 2)}}
        res[rows[0]["agent"]] = {**extra,
            "class": rows[0]["cls"], "model": rows[0]["model"], "calls": len(rows), "errors": len(rows) - len(ok),
            "ttft_median": round(statistics.median(tt), 2) if tt else None, "ttft_p90": round(q(tt, .9), 2) if tt else None,
            "ttft_max": round(max(tt), 2) if tt else None,
            "total_median": round(statistics.median(tot), 2) if tot else None,
            "tokens": sum(r.get("tokens", 0) for r in ok)}
    return res


def render(res):
    lines = [f"{'agent':12s} {'class':12s} {'calls':>5s} {'err':>3s} {'ttft med':>9s} {'p90':>7s} {'max':>7s} {'total med':>10s} {'tokens':>7s}"]
    for n, s in res.items():
        f = lambda v: "-" if v is None else f"{v:.1f}"
        lines.append(f"{n:12s} {s['class']:12s} {s['calls']:5d} {s['errors']:3d} {f(s['ttft_median']):>9s} {f(s['ttft_p90']):>7s} "
                     f"{f(s['ttft_max']):>7s} {f(s['total_median']):>10s} {s['tokens']:7d}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--base-url", help="override base_url from the file (e.g. http://127.0.0.1:11434 for plain Ollama)")
    ap.add_argument("--duration", type=float, help="override duration_s (seconds)")
    ap.add_argument("--out", default=None, help="log + summary directory (default: runs/<timestamp>)")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    base = a.base_url or cfg.get("base_url", "http://127.0.0.1:11435")
    dur = a.duration or cfg.get("duration_s", 600)
    out = a.out or os.path.join("runs", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    for fn in os.listdir(out):                       # logs are appended to: a reused folder would mix two runs
        if fn.endswith(".jsonl"):
            os.rename(os.path.join(out, fn), os.path.join(out, fn + ".old"))
    print(f"agents -> {base}  for {dur:.0f}s, logs in {out}", flush=True)
    procs = []
    for i, ag in enumerate(cfg["agents"]):
        cmd = [sys.executable, os.path.join(HERE, "agents.py"), ag["kind"], "--name", ag["name"], "--model", ag["model"],
               "--class", ag["class"], "--base-url", base, "--num-ctx", str(cfg.get("num_ctx", 4096)),
               "--num-predict", str(ag.get("num_predict", 128)), "--every-s", str(ag.get("every_s", 0 if ag["kind"] == "batch" else 30)),
               "--duration", str(dur), "--start-delay", str(ag.get("start_delay", 0)), "--log-dir", out, "--seed", str(i + 1)]
        if ag.get("keep_alive"):
            cmd += ["--keep-alive", str(ag["keep_alive"])]
        procs.append(subprocess.Popen(cmd))
    try:
        for p in procs:
            p.wait()
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()
        print("interrupted; summarising what finished", flush=True)
    res = summarise(out)
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(render(res))


if __name__ == "__main__":
    main()
