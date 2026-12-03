#!/usr/bin/env python3
"""Is a model run through lsched really slower than the same model called directly?

    python3 speed_ab.py                       # largest installed chat model that fits, 9 rounds
    python3 speed_ab.py --model qwen2.5:14b --rounds 12 --num-predict 128
    python3 speed_ab.py --dry-run             # logic check against a fake Ollama

Three arms, same model, same prompt, temperature 0, model kept warm; speed is always Ollama's own
eval_count / eval_duration (generation only, no load or client time):

  U  direct, non-streaming   /api/generate stream=false             (what the earlier baselines used)
  S  direct, streaming       /api/generate stream=true, no lsched   (isolates streaming)
  M  managed                 an lsched job running examples/ollama_agent.py (streaming + lsched)

Arm order is rotated every round (U S M / S M U / M U S ...), so heat and drift hit every arm equally
and an effect of ORDER cannot masquerade as an effect of lsched. GPU temperature, SM clock, power
and throttle reasons are logged every second and attached to each run.
Reading the result:  M-S  = cost of lsched itself;  S-U = cost of streaming;  M-U = total.
"""
import argparse
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lsched import inventory as inv_mod
from lsched.adapters.ollama import OllamaAdapter, OllamaError
from smoke_common import Phase, Telemetry, mean, num, unload_all

ap = argparse.ArgumentParser()
ap.add_argument("--url")
ap.add_argument("--model")
ap.add_argument("--rounds", type=int, default=9, help="rounds; each runs all 3 arms once (use a multiple of 3)")
ap.add_argument("--num-predict", type=int, default=128)
ap.add_argument("--num-ctx", type=int, default=4096)
ap.add_argument("--cooldown", type=float, default=0.0, help="seconds to idle between runs")
ap.add_argument("--dry-run", action="store_true")
ARGS = ap.parse_args()

PROMPT = "Explain the water cycle in detail for a curious teenager."   # == ollama_agent prompt #0
ARMS = ["U", "S", "M"]
NAMES = {"U": "direct, non-streaming", "S": "direct, streaming", "M": "managed by lsched"}


def sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def pearson(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pts) < 4:
        return None
    mx, my = mean([p[0] for p in pts]), mean([p[1] for p in pts])
    sx = math.sqrt(sum((p[0] - mx) ** 2 for p in pts))
    sy = math.sqrt(sum((p[1] - my) ** 2 for p in pts))
    return None if sx == 0 or sy == 0 else sum((p[0] - mx) * (p[1] - my) for p in pts) / (sx * sy)


def fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def speed_from_final(o):
    return o["eval_count"] / (o["eval_duration"] / 1e9) if o.get("eval_duration") else None


def run_U(ad):
    r = ad.generate(ARGS.model, PROMPT, num_predict=ARGS.num_predict, num_ctx=ARGS.num_ctx, timeout=600)
    return speed_from_final(r)


def run_S(ad):
    resp = ad.open_stream(ARGS.model, PROMPT, {"num_predict": ARGS.num_predict, "num_ctx": ARGS.num_ctx,
                                               "temperature": 0}, timeout=600)
    final = None
    for line in resp:
        if line.strip():
            o = json.loads(line)
            if o.get("error"):
                raise OllamaError(o["error"])
            if o.get("done"):
                final = o
                break
    resp.close()
    return speed_from_final(final) if final else None


def main():
    if ARGS.dry_run:
        import fake_ollama
        _, ARGS.url = fake_ollama.start(models={"big-a:14b": 9000, "tiny:1b": 500}, capacity_mb=16384)
        total = 16384
    else:
        inv = inv_mod.detect()
        total = inv.gpus[0].total_mb if inv.gpus else 0
    ad = OllamaAdapter(ARGS.url) if ARGS.url else OllamaAdapter.discover()[0]
    if ad is None or total == 0:
        print("[FAIL] no Ollama server or no GPU found")
        return 1
    import os
    os.environ["LSCHED_OLLAMA_URL"] = ad.base

    if not ARGS.model:
        tags = sorted((t for t in ad.tags() if "embed" not in t["name"]), key=lambda t: -t["size"])
        fits = [t["name"] for t in tags if t["size"] / 1048576 <= 0.85 * total]
        if not fits:
            print("[FAIL] no installed chat model fits on the GPU")
            return 1
        ARGS.model = fits[0]
    if ":" not in ARGS.model:
        ARGS.model += ":latest"
    rounds = max(3, ARGS.rounds - ARGS.rounds % 3) if ARGS.rounds % 3 else ARGS.rounds
    print(f"== speed A/B ({'DRY RUN' if ARGS.dry_run else 'REAL'}); model {ARGS.model}; {rounds} rounds x 3 arms; "
          f"num_predict {ARGS.num_predict}; Ollama {ad.base}")

    unload_all(ad)
    ad.load(ARGS.model, ARGS.num_ctx, timeout=900)
    time.sleep(1.0)
    mb = round(({m["name"]: m for m in ad.ps()}.get(ARGS.model, {}).get("size_vram", 0)) / 1048576) or 1000

    ph = Phase(ad, ARGS.dry_run, total)
    ph.num_ctx = ARGS.num_ctx
    tel = Telemetry(ARGS.dry_run)
    tel.start()
    errors = 0
    runs = []                                      # dicts: round, pos, arm, tps, t0, t1

    def run_M():
        jid = ph.submit(f"speed-{time.time_ns()}", ARGS.model, mb, prompts=1, num_predict=ARGS.num_predict,
                        cls="background")
        ph.drive(ph.finished(jid), 600)
        if ph.st.get(jid).state != "COMPLETED":
            raise OllamaError(f"managed job ended {ph.st.get(jid).state} ({ph.st.get(jid).reason})")
        return ph.tokens_per_s(jid)

    fn = {"U": lambda: run_U(ad), "S": lambda: run_S(ad), "M": run_M}
    try:
        # warm-up: one of each arm, discarded (first call after load is slower, imports, caches)
        for a in ARMS:
            fn[a]()
        for r in range(rounds):
            order = ARMS[r % 3:] + ARMS[:r % 3]
            for pos, a in enumerate(order):
                t0 = time.time()
                try:
                    tps = fn[a]()
                except OllamaError as e:
                    print(f"  round {r + 1} arm {a} failed: {e}")
                    errors += 1
                    tps = None
                t1 = time.time()
                runs.append({"round": r, "pos": pos, "arm": a, "tps": tps, "t0": t0, "t1": t1})
                if ARGS.cooldown:
                    time.sleep(ARGS.cooldown)
            print(f"  round {r + 1}/{rounds} done (" + " ".join(
                f"{x['arm']}={fmt(x['tps'])}" for x in runs[-3:]) + ")", flush=True)
    finally:
        tel.stop = True
        ph.close()
        unload_all(ad, settle=0)

    for x in runs:
        x.update(tel.window(x["t0"], x["t1"]))

    # ---- report ----------------------------------------------------------------------
    print("\n-- per-run (tok/s, GPU temp C, SM clock MHz, power W)")
    for x in runs:
        print(f"  r{x['round'] + 1:<2} pos{x['pos'] + 1} {x['arm']}  {fmt(x['tps']):>6} tok/s  "
              f"{fmt(x.get('temp'), 0):>4} C  {fmt(x.get('clk'), 0):>5} MHz  {fmt(x.get('power'), 0):>4} W"
              + (f"  THROTTLE {x['throttle']}" if x.get("throttle") else ""))
    print("\n-- per arm")
    by = {a: [x["tps"] for x in runs if x["arm"] == a and x["tps"]] for a in ARMS}
    for a in ARMS:
        v = by[a]
        if v:
            print(f"  {a} {NAMES[a]:<24} mean {mean(v):6.2f}  sd {sd(v):4.2f}  min {min(v):6.2f}  max {max(v):6.2f}  n={len(v)}")

    def paired(a, b):
        d = []
        for r in range(rounds):
            xa = next((x["tps"] for x in runs if x["round"] == r and x["arm"] == a), None)
            xb = next((x["tps"] for x in runs if x["round"] == r and x["arm"] == b), None)
            if xa and xb:
                d.append(100.0 * (xa - xb) / xb)
        return d

    print("\n-- paired differences within each round (percent; + means the first arm is faster)")
    verdict = {}
    for a, b, what in (("M", "U", "total cost of lsched + streaming"), ("S", "U", "cost of streaming alone"),
                       ("M", "S", "cost of lsched itself")):
        d = paired(a, b)
        if len(d) < 3:
            print(f"  {a} vs {b}: too few paired rounds")
            continue
        m, se = mean(d), sd(d) / math.sqrt(len(d))
        faster = sum(1 for x in d if x > 0.05)
        slower = sum(1 for x in d if x < -0.05)
        sig = abs(m) > 2 * se
        verdict[(a, b)] = (m, se, sig)
        print(f"  {a} vs {b} ({what}): {m:+.1f}% +/- {se:.1f} (SE), {a} faster in {faster}, slower in {slower}, tied in {len(d) - faster - slower} of {len(d)} rounds"
              f"  -> {'detectable' if sig else 'not distinguishable from noise'}")

    print("\n-- is it heat?")
    tps_all = [x["tps"] for x in runs]
    for key, label in (("temp", "GPU temperature"), ("clk", "SM clock")):
        c = pearson([x.get(key) for x in runs], tps_all)
        print(f"  correlation of tok/s with {label}: {fmt(c, 2)}")
    temps = [x["temp"] for x in runs if x.get("temp") is not None]
    if temps:
        print(f"  GPU temp over the run: {min(temps):.0f} -> {max(temps):.0f} C; "
              f"throttle flags seen: {sorted({t for x in runs for t in x.get('throttle', [])}) or 'none'}")
    else:
        print("  no GPU telemetry available (dry run, or nvidia-smi gave nothing)")

    # position effect: does the 1st/2nd/3rd run of a round differ regardless of arm?
    pos_means = [mean([x["tps"] for x in runs if x["pos"] == p and x["tps"]] or [0]) for p in range(3)]
    print(f"  mean tok/s by position in the round (1st/2nd/3rd, arms rotated): "
          f"{pos_means[0]:.2f} / {pos_means[1]:.2f} / {pos_means[2]:.2f}")

    print("\n== conclusion")
    m = verdict.get(("M", "S")) or verdict.get(("M", "U"))
    if errors:
        print(f"  {errors} run(s) failed; results above are incomplete")
    if not m:
        print("  not enough data")
    else:
        mu = verdict.get(("M", "U"))
        if mu and mu[2] and mu[0] < 0:
            print(f"  managed runs ARE slower than direct ones by {abs(mu[0]):.1f}% even with arm order rotated; "
                  "see S vs U and M vs S to tell streaming from lsched.")
        elif mu:
            print("  with arm order rotated, no managed-vs-direct difference is detectable at this sample size. "
                  "That is the absence of evidence for an lsched cost, not proof of none; if the earlier gap "
                  "does not reappear, run order (heat/drift) is the likelier cause.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
