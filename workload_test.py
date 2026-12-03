#!/usr/bin/env python3
"""Multi-agent workload: the same agents, run directly against Ollama (U) and through lsched (M).

    python3 workload_test.py                       # 2 reps of each arm, ~6-8 min per run (see WORKLOAD.md)
    python3 workload_test.py --reps 3 --cooldown-s 120
    python3 workload_test.py --arms U,M,D          # also the "drain" arm (see below); 3 arms x 2 reps ~ 1 h
    python3 workload_test.py --dry-run             # logic check against a fake Ollama (seconds, not minutes)

Arms:  U unmanaged | M lsched, agents abort the request in flight when preempted (the original behaviour) |
       D lsched, agents finish the current item before yielding and report time-to-yield (item-boundary yield) |
       N lsched without model-affinity ordering | P lsched + freeze co-resident background jobs during a chat question

The workload (all arrival times are fixed, so both arms see the same demand):
    summarizer  (background, batch model)   t=0       N documents -> 3-bullet summaries
    reviewer    (background, review model)  after the summarizer: critiques every summary
    router      (service, tiny model)       every ~20 s, a few short classifications
    chat        (interactive, chat model)   every ~40 s, one user question  <- the latency we care about
Arms alternate in ABBA order, models are unloaded before every run, and a cooldown separates runs, because
this GPU slows down as it heats (README). Results: workload_results/<timestamp>/ (events, results.json).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lsched import inventory as inv_mod
from lsched.adapters.ollama import OllamaAdapter, OllamaError
from lsched.spec import JobSpec
from smoke_common import OVERHEAD_MB, Phase, Sampler, Telemetry, mean, probe_reserve, unload_all
from lsched import calibration
from lsched.calibration import probe_pairs

AGENT = str(ROOT / "examples" / "workload_agent.py")

ap = argparse.ArgumentParser()
ap.add_argument("--url")
ap.add_argument("--batch-model", default="mistral-nemo")
ap.add_argument("--review-model", default="qwen2.5:14b")
ap.add_argument("--chat-model", default="qwen2.5:14b")
ap.add_argument("--router-model", default="llama3.2:1b")
ap.add_argument("--docs", type=int, default=30, help="documents the summarizer/reviewer pipeline processes")
ap.add_argument("--batch-tokens", type=int, default=140)
ap.add_argument("--review-tokens", type=int, default=90)
ap.add_argument("--chat-first", type=float, default=20)
ap.add_argument("--chat-every", type=float, default=40)
ap.add_argument("--chat-n", type=int, default=8)
ap.add_argument("--chat-tokens", type=int, default=120)
ap.add_argument("--router-first", type=float, default=10)
ap.add_argument("--router-every", type=float, default=20)
ap.add_argument("--router-n", type=int, default=14)
ap.add_argument("--router-items", type=int, default=4)
ap.add_argument("--router-tokens", type=int, default=6)
ap.add_argument("--num-ctx", type=int, default=4096)
ap.add_argument("--router-cpu", action="store_true",
                help="run the router model on the CPU only (num_gpu 0): it takes no VRAM, so it never competes for the card")
ap.add_argument("--heavy", action="store_true",
                help="oversubscribed scenario: adds an independent background 'tagger' on a third model (--extra-model), "
                     "so batch, chat and tagger together need more VRAM than the card has even at a small --num-ctx")
ap.add_argument("--extra-model", default="qwen2.5:7b", help="model of the tagger in --heavy")
ap.add_argument("--tag-tokens", type=int, default=40, help="output cap per tagger item (it writes one sentence, ~25 tokens)")
ap.add_argument("--tag-docs", type=int, default=120,
                help="items the tagger processes. It must keep the third model busy for the whole run (minutes), "
                     "or the card is only oversubscribed for the first seconds")
ap.add_argument("--vram-reserve-mb", default="auto",
                help="VRAM lsched never plans on. 'auto' (default): load the models that run together and check that Ollama really "
                     "keeps them resident; if it evicts one although the sizes add up to less than the card, lsched is told to "
                     "reserve the difference. A number sets it by hand (0 = off).")
ap.add_argument("--legacy-reserve", action="store_true",
                help="auto mode: turn a conflicting pair into a global VRAM reserve (v15 behaviour) instead of refusing only that "
                     "pair (default since v16)")
ap.add_argument("--probe-one-order", action="store_true",
                help="auto reserve: load each model pair in one order only (v13 behaviour, faster, can miss a pair that thrashes "
                     "when the bigger model is loaded second)")
ap.add_argument("--reps", type=int, default=2, help="runs per arm; arms alternate in ABBA order")
ap.add_argument("--arms", default="U,M", help="U unmanaged, M lsched (abort on preempt), D lsched (drain at item boundary + yield hint), "
                "N lsched like M but with model-affinity ordering switched off, "
                "P lsched like M plus freezing co-resident background jobs (the tagger) while a chat question runs; use with --heavy")
ap.add_argument("--independent", action="store_true",
                help="the reviewer does not wait for the summarizer (it reviews canned summaries): two batch jobs on different models, "
                     "so model-affinity ordering has something to choose between")
ap.add_argument("--preload", action="store_true",
                help="before the clock starts, load the chat and router models (big one first) in EVERY arm: arm U warms them with "
                     "plain loads, lsched arms with Daemon.preload (pinned). Measures what a start-up preload buys; the loads are "
                     "not part of the timed run (but do appear in the Ollama model-load count)")
ap.add_argument("--preload-refresh-s", type=float, default=60.0,
                help="lsched arms: how often preloaded models get keep_alive re-asserted (0 = off); for an on/off comparison")
ap.add_argument("--cooldown-s", type=float, default=90)
ap.add_argument("--max-run-s", type=float, default=2400)
ap.add_argument("--out", default=str(ROOT / "workload_results"))
ap.add_argument("--dry-run", action="store_true")
A = ap.parse_args()

if A.dry_run:                       # tiny, fast scenario against the fake server
    A.batch_model, A.review_model, A.chat_model, A.router_model = "nemo:12b", "qwen:14b", "qwen:14b", "tiny:1b"
    A.extra_model = "mid:7b"
    A.tag_docs, A.tag_tokens = 30, 8
    A.docs, A.batch_tokens, A.review_tokens, A.chat_tokens = 6, 25, 12, 10
    A.chat_first, A.chat_every, A.chat_n = 3.0, 5.0, 4
    A.router_first, A.router_every, A.router_n, A.router_items, A.router_tokens = 1.0, 4.0, 4, 2, 3
    A.cooldown_s, A.reps = 1.0, 1


def full(n):
    return n if ":" in n else n + ":latest"


for _n in ("batch_model", "review_model", "chat_model", "router_model"):
    setattr(A, _n, full(getattr(A, _n)))


# ---------------------------------------------------------------------------------------------- scenario
def scenario():
    ev = [dict(name="summarizer", role="summarizer", model=A.batch_model, t=0.0, after=None, cls="background",
               n=A.docs, num_predict=A.batch_tokens, item0=0),
          dict(name="reviewer", role="reviewer", model=A.review_model, t=0.0 if A.independent else None,
               after=None if A.independent else "summarizer", cls="background", n=A.docs, num_predict=A.review_tokens,
               item0=0, canned=A.independent)]
    if A.heavy:
        ev.append(dict(name="tagger", role="tagger", model=A.extra_model, t=0.0, after=None, cls="background",
                       n=A.tag_docs, num_predict=A.tag_tokens, item0=0))
    for k in range(A.chat_n):
        ev.append(dict(name=f"chat-{k}", role="chat", model=A.chat_model, t=A.chat_first + k * A.chat_every, after=None,
                       cls="interactive", n=1, num_predict=A.chat_tokens, item0=k))
    for k in range(A.router_n):
        ev.append(dict(name=f"router-{k}", role="router", model=A.router_model, t=A.router_first + k * A.router_every,
                       after=None, cls="service", n=A.router_items, num_predict=A.router_tokens, item0=k * A.router_items,
                       cpu=A.router_cpu))
    return ev


def command(e, data_dir, arrive_ts, yield_mode="abort"):
    return [sys.executable, AGENT, "--yield", yield_mode, "--role", e["role"], "--model", e["model"], "--label", e["name"],
            "--workdir", str(data_dir), "--arrive-ts", f"{arrive_ts:.3f}", "--n", str(e["n"]),
            "--item0", str(e["item0"]), "--num-predict", str(e["num_predict"]), "--num-ctx", str(A.num_ctx),
            *(["--canned"] if e.get("canned") else []), *(["--cpu"] if e.get("cpu") else [])]


# ---------------------------------------------------------------------------------------------- arm U
def run_unmanaged(sc, run_dir, url):
    data = run_dir / "data"
    data.mkdir(parents=True)
    t0 = time.time()
    launched, procs, rc, log = set(), {}, {}, {}
    env0 = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), LSCHED_OLLAMA_URL=url)
    while True:
        now = time.time() - t0
        for e in sc:
            n = e["name"]
            if n in launched:
                continue
            if e["after"] is not None:
                if e["after"] not in rc:
                    continue
                if rc[e["after"]] != 0:
                    launched.add(n)
                    rc[n] = "skipped"
                    continue
            elif now < e["t"]:
                continue
            d = run_dir / "jobs" / n
            d.mkdir(parents=True)
            lf = open(d / "stdout.log", "ab")
            procs[n] = subprocess.Popen(command(e, data, time.time()), cwd=str(d), stdout=lf, stderr=subprocess.STDOUT,
                                        env=dict(env0, LSCHED_DIR=str(d), LSCHED_JOB_ID="0"))
            lf.close()
            launched.add(n)
        for n, pr in list(procs.items()):
            r = pr.poll()
            if r is not None:
                rc[n] = r
                del procs[n]
        if len(rc) == len(sc):
            break
        if now > A.max_run_s:
            for pr in procs.values():
                pr.kill()
            for n in procs:
                rc[n] = "timeout"
            break
        time.sleep(0.2)
    return {"t0": t0, "t_end": time.time(), "rc": rc}


# ---------------------------------------------------------------------------------------------- arm M
def prewarm_list(sizes):
    """Chat and router model for --preload, biggest first (a 14B loaded after an idle 7B drops the 7B; here only these two)."""
    ms = {A.chat_model} | ({A.router_model} if not A.router_cpu else set())
    return sorted(ms, key=lambda m: -sizes.get(m, 0))


def run_managed(sc, run_dir, ad, total_mb, sizes, yield_mode="abort", affinity=True, cpu_ram=None, reserve_mb=0.0, pause=False,
                conflicts=(), prewarm=()):
    cpu_ram = cpu_ram or {}
    data = run_dir / "data"
    data.mkdir(parents=True)
    ph = Phase(ad, A.dry_run, total_mb, vram_reserve_mb=reserve_mb)
    ph.d.set_conflicts(calibration.conflict_pairs({"conflicts": list(conflicts)}))
    ph.num_ctx = A.num_ctx
    ph.d.cfg.affinity_bonus = ph.d.cfg.affinity_bonus if affinity else 0.0
    ph.d.cfg.pause_coresident = pause
    ph.d.cfg.preload_refresh_s = A.preload_refresh_s
    if prewarm:
        got = ph.d.preload([(m, sizes[m]) for m in prewarm], num_ctx=A.num_ctx, wait=True, timeout=900)
        print("   startup preload (before the clock): " + ", ".join(f"{m} {st}" for m, st in got), flush=True)
    t0 = time.time()
    ids = {}
    final = {}
    try:
        while True:
            now = time.time() - t0
            for e in sc:
                n = e["name"]
                if n in ids:
                    continue
                if e["after"] is not None:
                    if e["after"] not in ids:
                        continue
                elif now < e["t"]:
                    continue
                cpu_only = bool(e.get("cpu"))             # no VRAM: the ledger tracks RAM for it, not a model
                spec = JobSpec(name=n, command=command(e, data, time.time(), yield_mode), cls=e["cls"], cpus=1,
                               ram_mb=600 + (cpu_ram.get(e["model"], 0) if cpu_only else 0),
                               model=None if cpu_only else e["model"], model_vram_mb=0 if cpu_only else sizes[e["model"]],
                               max_wall_s=A.max_run_s,
                               grace_s=20, max_requeues=20,
                               depends_on=[ids[e["after"]]] if e["after"] else [])
                ids[n] = ph.st.submit(spec)
            ph.d.tick()
            if len(ids) == len(sc) and all(ph.st.get(i).state in ("COMPLETED", "FAILED", "KILLED", "CANCELLED")
                                           for i in ids.values()):
                break
            if now > A.max_run_s:
                break
            time.sleep(0.15)
        t_end = time.time()
        rows = ph.st.audit_rows()
        (run_dir / "audit.json").write_text(json.dumps([{"event": r["event"], "job_id": r["job_id"], "ts": r["ts"],
                                                          "detail": r["detail"]} for r in rows], default=str))
        rc = {n: ph.st.get(i).state + ("" if ph.st.get(i).state == "COMPLETED" else f" ({ph.st.get(i).reason})")
              for n, i in ids.items()}
        # states other than COMPLETED are failures
        rc = {n: (0 if v == "COMPLETED" else v) for n, v in rc.items()}
        final = {"t0": t0, "t_end": t_end, "rc": rc,
                 "preempts": sum(1 for r in rows if r["event"] == "PREEMPT"),
                 "requeues": sum(ph.st.get(i).requeues for i in ids.values()),
                 "evictions": sum(1 for r in rows if r["event"] == "MODEL_EVICT"),
                 "preempt_timeouts": sum(1 for r in rows if r["event"] == "PREEMPT_TIMEOUT"),
                 "pauses": sum(1 for r in rows if r["event"] == "PAUSE"),
                 "paused_s": sum(json.loads(r["detail"]).get("paused_s", 0.0) for r in rows if r["event"] == "RESUME"),
                 "audit_ok": ph.st.verify_audit()[0]}
    finally:
        ph.close()
    return final


# ---------------------------------------------------------------------------------------------- metrics
def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def med(xs):
    xs = [x for x in xs if x is not None]
    return pct(xs, 0.5)


def metrics(run_dir, res, sampler):
    ev = []
    p = run_dir / "data" / "events.jsonl"
    if p.exists():
        ev = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    by = {}
    for e in ev:
        by.setdefault(e["label"], []).append(e)
    t0 = res["t0"]
    agents = {}
    for lab, es in by.items():
        st = [e for e in es if e["event"] == "start"]
        arrive = st[0].get("arrive_ts") if st else None
        ft = [e["ts"] for e in es if e["event"] == "first_token"]
        dn = [e["ts"] for e in es if e["event"] == "done"]
        toks = sum(e.get("eval_count", 0) for e in es if e["event"] == "item_done")
        agents[lab] = {"role": es[0]["role"], "arrive": arrive,
                       "ttft": (min(ft) - arrive) if ft and arrive else None,
                       "total": (max(dn) - arrive) if dn and arrive else None,
                       "done_at": (max(dn) - t0) if dn else None, "tokens": toks,
                       "attempts": len(st), "preempted": sum(1 for e in es if e["event"] == "preempted"),
                       "errors": sum(1 for e in es if e["event"] == "error")}
    chat = [v for k, v in agents.items() if v["role"] == "chat"]
    router = [v for k, v in agents.items() if v["role"] == "router"]
    failed = [n for n, r in res["rc"].items() if r != 0]
    sdone = (agents.get("summarizer") or {}).get("done_at")
    # chat questions that arrived while the summarizer was still running: the contended ones. The number of them
    # differs between arms if the summarizer takes longer in one, which skews a plain median over all questions.
    cont = [c["ttft"] for c in chat if sdone is not None and c["arrive"] is not None and c["arrive"] - t0 < sdone]
    rtot = [r["total"] for r in router if r["total"] is not None]
    done_times = [v["done_at"] for v in agents.values() if v["done_at"] is not None]
    tokens = sum(v["tokens"] for v in agents.values())
    makespan = (max(done_times) if done_times else None)
    # what Ollama did meanwhile
    loads, prev, max_res, min_frac = 0, set(), 0, None
    for _, s in sampler.ps:
        cur = set(s)
        loads += len(cur - prev)
        prev = cur
        max_res = max(max_res, len(cur))
        for sz, v in s.values():
            if sz and (v or not A.router_cpu):          # a model that is CPU-only on purpose has no GPU share to report
                min_frac = v / sz if min_frac is None else min(min_frac, v / sz)
    return {
        "t0": t0, "pauses": res.get("pauses"), "paused_s": res.get("paused_s"),
        "chat_ttft_med": med([c["ttft"] for c in chat]), "chat_ttft_p90": pct([c["ttft"] for c in chat if c["ttft"] is not None], 0.9),
        "chat_ttft_max": max([c["ttft"] for c in chat if c["ttft"] is not None] or [None]) if chat else None,
        "chat_total_med": med([c["total"] for c in chat]), "chat_done": sum(1 for c in chat if c["total"] is not None),
        "chat_n": len(chat), "router_total_med": med([r["total"] for r in router]),
        "chat_contended_med": med(cont), "chat_contended_n": len([x for x in cont if x is not None]),
        "router_mean": (sum(rtot) / len(rtot)) if rtot else None, "router_p90": pct(rtot, 0.9), "router_max": max(rtot) if rtot else None,
        "router_done": sum(1 for r in router if r["total"] is not None), "router_n": len(router),
        "summarizer_done": (agents.get("summarizer") or {}).get("done_at"),
        "pipeline_done": (agents.get("reviewer") or {}).get("done_at"),
        "tagger_done": (agents.get("tagger") or {}).get("done_at"),
        "tagger_tokens": (agents.get("tagger") or {}).get("tokens"),
        "makespan": makespan, "tokens": tokens, "tok_per_s": (tokens / makespan) if makespan else None,
        "model_loads": loads, "max_resident": max_res, "min_gpu_frac": min_frac, "failed": failed,
        "preempts": res.get("preempts"), "requeues": res.get("requeues"), "evictions": res.get("evictions"),
        "preempt_timeouts": res.get("preempt_timeouts"), "yield_text": yield_text(by.get("summarizer", [])),
        "agents": agents,
    }


def yield_text(es):
    """For a batch agent: how often it stopped, how (mid-item abort vs item boundary) and how long it was away.
    away = from the moment it stopped until its next first token; restart = until its next process start."""
    es = sorted(es, key=lambda e: e["ts"])
    stops = [e for e in es if e["event"] in ("preempted", "yielded")]
    if not stops:
        return ""
    away, restart = [], []
    for st in stops:
        nxt = [e for e in es if e["event"] == "start" and e["ts"] > st["ts"]]
        if not nxt:
            continue
        restart.append(nxt[0]["ts"] - st["ts"])
        ft = [e for e in es if e["event"] == "first_token" and e["ts"] > nxt[0]["ts"]]
        if ft:
            away.append(ft[0]["ts"] - st["ts"])
    ab = sum(1 for e in stops if e["event"] == "preempted")
    mean_ = lambda xs: (sum(xs) / len(xs)) if xs else None
    return (f"{len(stops)} stops ({ab} aborted mid-item, {len(stops) - ab} at an item boundary); away from the GPU "
            f"{f(mean_(away))}s on average until its next token ({f(mean_(restart))}s until the process restarted)")


def f(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------------------------- main
def main():
    arms = [a.strip().upper() for a in A.arms.split(",") if a.strip()]
    if any(a not in ("U", "M", "D", "N", "P") for a in arms):
        print("[FAIL] --arms takes U, M, D, N and/or P")
        return 1
    if "P" in arms and not A.heavy:
        print("   note: arm P only differs from M when something else shares the card with a chat question; without --heavy "
              "nothing does (the summarizer is evicted for the chat model anyway), so P and M will look the same")
    if A.dry_run:
        import fake_ollama
        _, A.url = fake_ollama.start(models={"nemo:12b": 9000, "qwen:14b": 9000, "tiny:1b": 1300, "mid:7b": 5000},
                                     capacity_mb=16384,
                                     tok_by_model={"nemo:12b": 0.04, "qwen:14b": 0.04, "tiny:1b": 0.01, "mid:7b": 0.03})
        total = 16384
    else:
        inv = inv_mod.detect()
        total = inv.gpus[0].total_mb if inv.gpus else 0
    ad = OllamaAdapter(A.url) if A.url else OllamaAdapter.discover()[0]
    if ad is None or total == 0:
        print("[FAIL] no Ollama server or no GPU found")
        return 1
    url = ad.base
    os.environ["LSCHED_OLLAMA_URL"] = url
    if A.router_cpu and A.router_model in (A.batch_model, A.review_model, A.chat_model, A.extra_model):
        print("[FAIL] --router-cpu needs a router model that no other agent uses (it would load on the CPU for them too)")
        return 1
    models = sorted({A.batch_model, A.review_model, A.chat_model, A.router_model} | ({A.extra_model} if A.heavy else set()))
    installed = {t["name"] for t in ad.tags()}
    missing = [m for m in models if m not in installed]
    if missing:
        print("[FAIL] models not installed; run:\n" + "\n".join(f"    ollama pull {m.replace(':latest', '')}" for m in missing))
        return 1

    # calibration: load each model once to learn its real in-VRAM size (declared to lsched in arm M). It also
    # reads every file once, so neither arm starts with a colder page cache than the other.
    sizes, parts, cpu_ram = {}, [], {}
    for m in models:
        unload_all(ad, settle=0 if A.dry_run else 2.0)
        cpu_only = A.router_cpu and m == A.router_model
        ad.load(m, A.num_ctx, timeout=900, options={"num_gpu": 0} if cpu_only else None)
        time.sleep(1.0)
        ps = {x["name"]: x for x in ad.ps()}.get(m, {})
        if cpu_only:                                   # no VRAM; it takes RAM instead
            sizes[m], cpu_ram[m] = 0, round(ps.get("size", 0) / 1048576)
            parts.append(f"{m} CPU only, {cpu_ram[m]} MB RAM" + ("" if not ps.get("size_vram") else
                         f" (WARNING: {round(ps['size_vram'] / 1048576)} MB landed on the GPU)"))
            continue
        sizes[m] = round(ps.get("size_vram", 0) / 1048576)
        fr = (ps.get("size_vram", 0) / ps["size"]) if ps.get("size") else 0
        parts.append(f"{m} {sizes[m]} MB" + ("" if fr >= 0.97 else f" ({100 * fr:.0f}% on GPU!)"))
    unload_all(ad, settle=0 if A.dry_run else 2.0)
    print(f"== multi-agent workload ({'DRY RUN' if A.dry_run else 'REAL'}); GPU {total} MB; Ollama {url}")
    print("   model sizes in VRAM at num_ctx %d: %s" % (A.num_ctx, "; ".join(parts)))
    peak = sizes[A.batch_model] + sizes[A.chat_model] + (0 if A.router_model in (A.batch_model, A.chat_model) else sizes[A.router_model])
    if A.review_model not in (A.batch_model, A.chat_model, A.router_model):
        peak = max(peak, sizes[A.review_model] + sizes[A.chat_model])
    if A.heavy and A.extra_model not in (A.batch_model, A.chat_model, A.router_model):
        peak += sizes[A.extra_model]
    print(f"   batch + chat + router models together need ~{peak} MB (+overhead) of {total} MB: "
          + ("VRAM CONTENTION expected" if peak > 0.95 * total else
             "WARNING: they fit together, so there is little contention and the arms may not differ; use bigger models"))
    reserve, conflicts = 0.0, []
    if any(a_ in ("N", "M", "D", "P") for a_ in arms):
        if A.vram_reserve_mb == "auto":
            gpu_models = [m for m in (A.batch_model, A.chat_model, A.router_model, A.extra_model if A.heavy else None)
                          if m and not (A.router_cpu and m == A.router_model)]
            both = not A.probe_one_order
            how = "each pair loaded in both orders" if both else "each pair loaded in one order only"
            if A.legacy_reserve:
                reserve, lines = probe_reserve(ad, total, sizes, list(dict.fromkeys(gpu_models)), A.num_ctx,
                                               settle=0 if A.dry_run else 2.0, both_orders=both)
            else:
                conflicts, lines = probe_pairs(ad, total, sizes, list(dict.fromkeys(gpu_models)), A.num_ctx, OVERHEAD_MB,
                                               settle=0 if A.dry_run else 2.0, both_orders=both)
            print(f"   co-residency probe (does Ollama keep these models loaded together, {how}?):")
            for ln in lines:
                print("     " + ln)
            if conflicts:
                print("   lsched will not " + "; ".join(
                    (f"load {c['second']} while {c['first']} is resident" if c.get("directed") else f"place {c['a']} + {c['b']} together")
                    for c in conflicts))
        else:
            reserve = float(A.vram_reserve_mb)
        print(f"   lsched plans with a VRAM reserve of {reserve:.0f} MB" + (" (probe result)" if A.vram_reserve_mb == "auto" and A.legacy_reserve else ""))
    if A.dry_run:
        print("   DRY RUN: the fake server does not queue or throttle like Ollama, so these numbers say nothing about lsched")
    sc = scenario()
    print(f"   {len(sc)} agents: {A.docs} docs through summarizer({A.batch_model}) -> reviewer({A.review_model}); "
          f"{A.chat_n} chat questions every {A.chat_every:.0f}s ({A.chat_model}); {A.router_n} router jobs ({A.router_model}"
          f"{', CPU only' if A.router_cpu else ''})" + (f"; plus a background tagger ({A.extra_model}, {A.tag_docs} items)" if A.heavy else ""))

    order = []
    for r in range(A.reps):
        pair = list(arms) if r % 2 == 0 else list(reversed(arms))      # forward, then reversed: positions balance
        order += [(r, a) for a in pair]
    out = Path(A.out).resolve() / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    tel = Telemetry(A.dry_run)
    tel.start()
    runs = []
    try:
        for idx, (rep, arm) in enumerate(order):
            if idx:
                time.sleep(A.cooldown_s)
            unload_all(ad, settle=0 if A.dry_run else 3.0)
            run_dir = out / f"run{idx + 1}-{arm}"
            sm = Sampler(ad, A.dry_run)
            sm.start()
            print(f"\n-- run {idx + 1}/{len(order)}: arm {arm} ({'unmanaged' if arm == 'U' else 'lsched'}), rep {rep + 1}", flush=True)
            if arm == "U" and A.preload:
                for pm in prewarm_list(sizes):
                    ad.load(pm, A.num_ctx, timeout=900)
                print("   startup preload (before the clock): " + ", ".join(prewarm_list(sizes)), flush=True)
            res = (run_unmanaged(sc, run_dir, url) if arm == "U" else
                   run_managed(sc, run_dir, ad, total, sizes, "item" if arm == "D" else "abort", affinity=(arm != "N"), cpu_ram=cpu_ram,
                               reserve_mb=reserve, pause=(arm == "P"), conflicts=conflicts,
                               prewarm=prewarm_list(sizes) if A.preload else ()))
            sm.stop = True
            time.sleep(0.4)
            m = metrics(run_dir, res, sm)
            m.update({"arm": arm, "rep": rep, "run": idx + 1, "preload": A.preload, "wall": res["t_end"] - res["t0"], **{
                "gpu_" + k: v for k, v in tel.window(res["t0"], res["t_end"]).items() if k in ("temp", "clk", "throttle")}})
            runs.append(m)
            (out / "results.json").write_text(json.dumps(runs, indent=1, default=str))   # saved after every run, so an aborted test keeps what finished
            print(f"   chat TTFT median {f(m['chat_ttft_med'])}s p90 {f(m['chat_ttft_p90'])}s max {f(m['chat_ttft_max'])}s "
                  f"({m['chat_done']}/{m['chat_n']} answered); router total median {f(m['router_total_med'])}s "
                  f"({m['router_done']}/{m['router_n']}); summarizer done {f(m['summarizer_done'], 0)}s, pipeline done "
                  f"{f(m['pipeline_done'], 0)}s, makespan {f(m['makespan'], 0)}s; {m['tokens']} tokens "
                  f"({f(m['tok_per_s'])} tok/s); Ollama model loads {m['model_loads']}, max co-resident {m['max_resident']}, "
                  f"min GPU share {f(None if m['min_gpu_frac'] is None else 100 * m['min_gpu_frac'], 0)}%"
                  + (f"; lsched preempts {m['preempts']}, requeues {m['requeues']}, evictions {m['evictions']}, "
                     f"grace timeouts {m['preempt_timeouts']}" if arm in ("M", "D", "N", "P") else "")
                  + (f", pauses {m['pauses']} ({f(m['paused_s'])}s frozen in total)" if arm == "P" else "")
                  + f"; GPU {f(m.get('gpu_temp'), 0)} C"
                  + (f" THROTTLE {m['gpu_throttle']}" if m.get("gpu_throttle") else "")
                  + (f"\n   batch yields: {m['yield_text']}" if m.get("yield_text") else "")
                  + (f"\n   FAILED agents: {m['failed']}" if m["failed"] else ""), flush=True)
    finally:
        tel.stop = True
        try:
            unload_all(ad, settle=0)
        except Exception as e:  # noqa: BLE001 - a slow server at clean-up must not lose the results of a finished test
            print(f"   (clean-up unload failed: {str(e)[:120]}; run `ollama stop <model>` by hand if a model is still loaded)", flush=True)

    (out / "results.json").write_text(json.dumps(runs, indent=1, default=str))
    report(runs, out)
    return 1 if any(r["failed"] for r in runs) else 0


def report(runs, out):
    print("\n== summary (per arm: median over reps [min..max])")
    keys = [("chat_contended_med", "chat TTFT, questions during summarizer (s)"),
            ("chat_ttft_med", "chat time-to-first-token, median (s)"), ("chat_ttft_p90", "chat time-to-first-token, p90 (s)"),
            ("chat_ttft_max", "chat time-to-first-token, worst (s)"), ("chat_total_med", "chat full answer, median (s)"),
            ("router_total_med", "router job, median (s)"), ("router_p90", "router job, p90 (s)"),
            ("router_max", "router job, worst (s)"), ("summarizer_done", "summarizer finished at (s)"),
            ("pipeline_done", "pipeline (reviewer) finished at (s)"), ("makespan", "whole workload finished at (s)"),
            ("tok_per_s", "generated tokens per second overall"), ("model_loads", "Ollama model loads")]
    if A.heavy:
        keys.insert(10, ("tagger_done", "tagger finished at (s)"))
        # Chat questions that arrived before the EARLIEST tagger finish seen in any run, i.e. while the tagger was running
        # in every run. A cut-off tied to each run's own tagger finish would count more questions in the arm whose tagger
        # runs longer (arm P freezes it), which would flatter or punish that arm.
        ends = [r["tagger_done"] for r in runs if r.get("tagger_done") is not None]
        if ends:
            cut = min(ends)
            for r in runs:
                xs = [a_["ttft"] for a_ in r["agents"].values() if a_["role"] == "chat" and a_["ttft"] is not None
                      and a_["arrive"] is not None and a_["arrive"] - r["t0"] < cut]
                r["chat_early_med"] = med(xs)
            keys.insert(1, ("chat_early_med", f"chat TTFT, questions in first {cut:.0f}s (tagger ran) (s)"))
    arms = [a for a in ("U", "N", "M", "D", "P") if any(r["arm"] == a for r in runs)]
    NAME = {"U": "U unmanaged", "N": "N lsched/no-affinity", "M": "M lsched/abort", "D": "D lsched/drain",
            "P": "P lsched+pause tagger"}
    print(f"   {'metric':<42}" + "".join(f"{NAME[a]:>30}" for a in arms))
    for k, label in keys:
        row = f"   {label:<42}"
        for a in arms:
            v = [r[k] for r in runs if r["arm"] == a and r[k] is not None]
            row += f"{(f(med(v), 1) + '  [' + f(min(v), 1) + '..' + f(max(v), 1) + ']') if v else 'n/a':>30}"
        print(row)
    for a in arms:
        rr = [r for r in runs if r["arm"] == a]
        print(f"   {a}: agents failed {sum(len(r['failed']) for r in rr)}, chat answered {sum(r['chat_done'] for r in rr)}/{sum(r['chat_n'] for r in rr)}"
              + (f", preempts {sum(r['preempts'] or 0 for r in rr)}, grace timeouts {sum(r['preempt_timeouts'] or 0 for r in rr)}"
                 if a in ("M", "D", "N", "P") else "")
              + (f", pauses {sum(r['pauses'] or 0 for r in rr)}, frozen {sum(r['paused_s'] or 0 for r in rr):.0f}s" if a == "P" else ""))
    tk = {a: med([r["tokens"] for r in runs if r["arm"] == a]) for a in arms}
    if tk.get("U") and tk.get("M") and abs(tk["M"] - tk["U"]) > 0.05 * tk["U"]:
        print(f"   WARNING: the arms generated different amounts of text (median {tk['U']:.0f} vs {tk['M']:.0f} tokens), "
              "so they did not do the same work; check FAILED agents before comparing")
    if A.heavy:
        tt = med([r["tagger_tokens"] for r in runs if r.get("tagger_tokens") is not None])
        per = (tt / A.tag_docs) if tt is not None else None
        if per is None or per < 5:
            print(f"   WARNING: the tagger produced only {('%.1f' % per) if per is not None else 'no'} tokens per item, so it "
                  "finished in seconds and the card was not oversubscribed for long; raise --tag-tokens or --tag-docs")
        else:
            print(f"   tagger: {tt:.0f} tokens over {A.tag_docs} items ({per:.0f} per item); it should run for minutes, "
                  "check 'tagger finished at' in the table")
    print("\n== reading it")
    if len(arms) < 2:
        print("   only one arm was run; nothing to compare")
        return
    METRICS = (("chat_contended_med", "chat TTFT while the summarizer ran", "lower"),
               *((("chat_early_med", "chat TTFT while the tagger ran", "lower"),) if A.heavy and any("chat_early_med" in r for r in runs) else ()),
               ("chat_ttft_p90", "chat p90 TTFT", "lower"),
               ("router_max", "router worst case", "lower"),
               ("summarizer_done", "summarizer finished at", "lower"),
               ("pipeline_done", "batch pipeline finished at", "lower"),
               *((("tagger_done", "tagger finished at", "lower"),) if A.heavy else ()),
               ("tok_per_s", "token throughput", "higher"))
    pairs = [(x, y) for x, y in (("U", "N"), ("U", "M"), ("U", "D"), ("U", "P"), ("N", "M"), ("M", "D"), ("M", "P"))
             if x in arms and y in arms]
    for x, y in pairs:
        xs = [r for r in runs if r["arm"] == x]
        ys = [r for r in runs if r["arm"] == y]
        print(f"   {NAME[y]} vs {NAME[x]}:")
        for k, label, better in METRICS:
            vx = [r[k] for r in xs if r[k] is not None]
            vy = [r[k] for r in ys if r[k] is not None]
            a, b = med(vx), med(vy)
            if a is None or b is None or a == 0:
                continue
            sp = [max(v) - min(v) for v in (vx, vy) if len(v) > 1]
            verdict = ("one run per arm: cannot tell signal from noise" if not sp else
                       ("larger than the rep-to-rep spread (%.1f)" % max(sp)) if abs(b - a) > max(sp) else
                       ("WITHIN the rep-to-rep spread (%.1f): not evidence of a difference" % max(sp)))
            print(f"      {label}: {a:.1f} -> {b:.1f} ({100 * (b - a) / a:+.0f}%; {better} is better) - {verdict}")
    nx = min(len([r for r in runs if r["arm"] == a]) for a in arms)
    print(f"   {nx} run(s) per arm. GPU temperature differed between runs (see per-run lines); the run order averages that "
          "out, it does not remove it. Interactive latency and batch cost trade against each other: read both. "
          "'TTFT while the summarizer ran' counts only chat questions that arrived before the summarizer finished, so "
          "arms where the summarizer runs longer are not penalised for having more contended questions.")


try:
    sys.exit(main())
except KeyboardInterrupt:
    print("\ninterrupted")
    sys.exit(130)
