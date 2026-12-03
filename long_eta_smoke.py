#!/usr/bin/env python3
"""How good are the wait estimates for a LONG job on a GPU that slows down as it heats up?

    python3 long_eta_smoke.py                      # ~4-5 min with a 14B model (45 prompts x 128 tokens)
    python3 long_eta_smoke.py --prompts 80         # longer = more throttling
    python3 long_eta_smoke.py --model qwen2.5:14b --cooldown-s 120   # start from a cooler GPU
    python3 long_eta_smoke.py --dry-run            # logic check against a fake Ollama

One long background job runs through lsched and uses every core, so a second small job has to wait
behind it. Every time the scheduler's queue note gives the waiter an estimate ("est. start in ~Ns"),
we log it, and once the long job ends we know the truth. Reported:

  * how soon the first estimate appeared (before that it only says "up to <wall limit>")
  * speed trend of the long job (first vs last fifth of its prompts) and GPU clock / temperature
  * accuracy per 10% progress bucket: predicted / actual (1.0 = perfect, >1 too pessimistic, <1 too optimistic)
  * the same for the NAIVE whole-attempt average, computed from the same samples, for comparison
  * whether the "at most Ns" upper bound was ever wrong (that would be a correctness bug)
  * whether the estimate drifts optimistic as the card slows down

Samples are also written to long_eta_samples.csv for later analysis.
"""
import argparse
import csv
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lsched import inventory as inv_mod
from lsched.adapters.ollama import OllamaAdapter
from smoke_common import Phase, Telemetry, unload_all

ap = argparse.ArgumentParser()
ap.add_argument("--url")
ap.add_argument("--model")
ap.add_argument("--prompts", type=int)
ap.add_argument("--num-predict", type=int)
ap.add_argument("--num-ctx", type=int, default=4096)
ap.add_argument("--cooldown-s", type=float, default=0.0, help="idle this long before starting (cooler GPU)")
ap.add_argument("--csv", default="long_eta_samples.csv")
ap.add_argument("--eta-safety", type=float, help="override the estimator's safety margin for this run (default: lsched's)")
ap.add_argument("--eta-min-progress", type=float, help="override progress needed before an estimate is shown")
ap.add_argument("--dry-run", action="store_true")
ARGS = ap.parse_args()

NOTE = re.compile(r"~(\d+)s \(#\d+ is (\d+)% done(, rough|, early - wide margin)?\); at most (\d+)s")
RESULTS = []


def record(name, status, detail):
    RESULTS.append((name, status, detail))
    print(f"[{status:<4}] {name}: {detail}", flush=True)


def fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def main():
    if ARGS.dry_run:
        import fake_ollama
        _, ARGS.url = fake_ollama.start(models={"big-a:14b": 9000, "tiny:1b": 500}, capacity_mb=16384)
        total = 16384
        ARGS.prompts = ARGS.prompts or 12
        ARGS.num_predict = ARGS.num_predict or 32
    else:
        inv = inv_mod.detect()
        total = inv.gpus[0].total_mb if inv.gpus else 0
        ARGS.prompts = ARGS.prompts or 45
        ARGS.num_predict = ARGS.num_predict or 128
    ad = OllamaAdapter(ARGS.url) if ARGS.url else OllamaAdapter.discover()[0]
    if ad is None or total == 0:
        record("L0 setup", "FAIL", "no Ollama server or no GPU found")
        return
    os.environ["LSCHED_OLLAMA_URL"] = ad.base

    if not ARGS.model:
        tags = sorted((t for t in ad.tags() if "embed" not in t["name"]), key=lambda t: -t["size"])
        fits = [t["name"] for t in tags if t["size"] / 1048576 <= 0.85 * total]
        if not fits:
            record("L0 setup", "FAIL", "no installed chat model fits on the GPU")
            return
        ARGS.model = fits[0]
    if ":" not in ARGS.model:
        ARGS.model += ":latest"
    print(f"== long-job estimator test ({'DRY RUN' if ARGS.dry_run else 'REAL'}); model {ARGS.model}; "
          f"{ARGS.prompts} prompts x {ARGS.num_predict} tokens; Ollama {ad.base}")

    unload_all(ad, settle=ARGS.cooldown_s or 2.0)
    ad.load(ARGS.model, ARGS.num_ctx, timeout=900)
    time.sleep(1.0)
    mb = round(({m["name"]: m for m in ad.ps()}.get(ARGS.model, {}).get("size_vram", 0)) / 1048576) or 1000
    unload_all(ad)                                  # the job itself pays the cold load, like a real one

    tel = Telemetry(ARGS.dry_run)
    tel.start()
    ph = Phase(ad, ARGS.dry_run, total)
    ph.num_ctx = ARGS.num_ctx
    samples, timeline = [], []        # samples: (t, predicted, progress%, rough, upper)
    try:
        if ARGS.eta_safety is not None:
            ph.d.cfg.eta_safety = ARGS.eta_safety
        if ARGS.eta_min_progress is not None:
            ph.d.cfg.eta_min_progress = ARGS.eta_min_progress
        margin = ph.d.cfg.eta_safety
        ncores = len(ph.d.inv.cores)
        bg = ph.submit("long-job", ARGS.model, mb, prompts=ARGS.prompts, num_predict=ARGS.num_predict,
                       cls="background", cpus=ncores, max_wall_s=7200)
        waiter = ph.submit("waiter", ARGS.model, mb, prompts=1, num_predict=8, cpus=1)

        def watch():
            now = time.time()
            timeline.append((now, ph.st.get(bg).progress))
            if ph.st.get(waiter).state == "PENDING":
                m = NOTE.search(ph.st.get(waiter).note or "")
                if m:
                    samples.append((now, float(m.group(1)), float(m.group(2)), m.group(3) or "", float(m.group(4))))
            return ph.finished(bg, waiter)()

        ph.drive(watch, 7200)
        tel.stop = True
        time.sleep(0.3)

        jb, jw = ph.st.get(bg), ph.st.get(waiter)
        t0, t_end, t_actual = ph.audit_ts("START", bg), ph.audit_ts("END", bg), ph.audit_ts("START", waiter)
        if jb.state != "COMPLETED" or jw.state != "COMPLETED" or None in (t0, t_actual):
            record("L1 long job", "FAIL", f"long job {jb.state} ({jb.reason}), waiter {jw.state} ({jw.reason})")
            return
        job_s = t_actual - t0
        post = [s for s in samples if t_actual - s[0] > 0]

        # ---- the long job itself: speed trend + GPU state -------------------------------------
        sp = []
        for l in ph.log(bg).splitlines():
            if l.startswith("OLLAMA_TOKENS"):
                kv = dict(x.split("=") for x in l.split()[1:])
                if int(kv.get("eval_ns", 0)):
                    sp.append(int(kv["eval"]) / (int(kv["eval_ns"]) / 1e9))
        k = max(1, len(sp) // 5)
        slow = (1 - (sum(sp[-k:]) / k) / (sum(sp[:k]) / k)) if len(sp) >= 2 * k else None
        w0, w1 = tel.window(t0, t0 + 10), tel.window(t_actual - 10, t_actual)
        gpu = (f"; GPU {fmt(w0.get('temp'), 0)}->{fmt(w1.get('temp'), 0)} C, SM clock "
               f"{fmt(w0.get('clk'), 0)}->{fmt(w1.get('clk'), 0)} MHz") if w0 and w1 else "; no GPU telemetry"
        record("L1 long job", "INFO", f"ran {job_s:.0f}s; generation speed first fifth {fmt(sum(sp[:k]) / k if sp else None)} -> "
               f"last fifth {fmt(sum(sp[-k:]) / k if sp else None)} tok/s "
               f"({'n/a' if slow is None else f'{100 * slow:+.0f}% slower'}){gpu}")

        if not post:
            record("L2 estimates", "WARN", "no estimates were shown (job too short?)")
            return

        # ---- estimates vs truth --------------------------------------------------------------
        first = post[0]
        rows = []
        for t, pred, g, rough, upper in post:
            actual = t_actual - t
            naive = (1 - g / 100) / (g / 100) * (t - t0) if g > 0 else None     # whole-attempt average
            rows.append({"t_rel": t - t0, "progress": g, "predicted": pred, "actual": actual,
                         "naive": naive, "upper": upper, "rough": rough == ", rough", "early": rough.startswith(", early"), **{k2: v for k2, v in tel.window(t, t).items()
                                                                              if k2 in ("temp", "clk")}})
        try:
            with open(ARGS.csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["t_rel", "progress", "predicted", "actual", "naive", "upper", "rough", "early", "temp", "clk"])
                w.writeheader()
                w.writerows(rows)
        except OSError:
            pass
        record("L2 first estimate", "INFO",
               f"first estimate after {first[0] - t0:.0f}s ({100 * (first[0] - t0) / job_s:.0f}% of the job; until then the note "
               f"only shows the wall limit); "
               f"{len(post)} samples, {sum(1 for r in rows if r['rough'])} flagged rough, "
               f"{sum(1 for r in rows if r['early'])} flagged early (<10% progress, wider margin)")

        usable = [r for r in rows if r["actual"] >= 1.0]
        print("\n   progress   n   estimator (pred/actual: median [min..max])      naive average (median)")
        for lo in range(0, 100, 10):
            b = [r for r in usable if lo <= r["progress"] < lo + 10]
            if not b:
                continue
            e = [r["predicted"] / r["actual"] for r in b]
            nv = [r["naive"] / r["actual"] for r in b if r["naive"]]
            print(f"   {lo:>2}-{lo + 9:<3}%  {len(b):>3}   x{median(e):5.2f}  [x{min(e):.2f}..x{max(e):.2f}]"
                  f"                        x{fmt(median(nv), 2)}")
        print()

        after = [r for r in usable if r["progress"] >= 25]
        viol = [r for r in rows if r["upper"] < r["actual"] - 1.0]      # 1s slack for tick/rounding
        problems, notes = [], []
        if viol:
            problems.append(f"'at most' bound was WRONG in {len(viol)} samples (worst: said {viol[0]['upper']:.0f}s, "
                            f"took {viol[0]['actual']:.0f}s)")
        if after:
            ratios = [r["predicted"] / r["actual"] for r in after]
            inband = sum(1 for x in ratios if 0.5 <= x <= 2.0) / len(ratios)
            tight = sum(1 for x in ratios if 0.7 <= x <= 1.4) / len(ratios)
            med = median(ratios)
            half = len(after) // 2
            m1, m2 = median(ratios[:half]), median(ratios[half:])
            nvm = median([r["naive"] / r["actual"] for r in after if r["naive"]])
            notes.append(f"from 25% progress on ({len(after)} samples): median x{med:.2f}, {100 * tight:.0f}% within x0.7..1.4, "
                         f"{100 * inband:.0f}% within x0.5..2.0; first half median x{fmt(m1, 2)}, second half x{fmt(m2, 2)}; "
                         f"naive average median x{fmt(nvm, 2)}")
            if inband < 0.8 or not (0.6 <= med <= 1.6):
                problems.append(f"estimates are not reliable here: only {100 * inband:.0f}% within x0.5..2.0 (median x{med:.2f})")
            if m1 and m2 and m2 < 0.85 * m1:
                notes.append("the estimate drifts OPTIMISTIC as the job proceeds (consistent with a card that keeps slowing)")
            elif m1 and m2 and m2 > 1.15 * m1:
                notes.append("the estimate drifts PESSIMISTIC as the job proceeds")
        else:
            problems.append("no estimates with >= 1s left after 25% progress to judge")
        if after:
            # What would other safety margins have shown on THESE samples? (approximation: the shown estimate is
            # remaining/rate * margin, so scale it; ignores the rarely-used overdue branch and the 1 s rounding)
            print(f"   what-if safety margin (estimate rescaled from the {margin:g} actually used; from 25% progress on):")
            print("      margin   median pred/actual   within x0.7..1.4   within x0.9..1.1   under-estimates (<x0.9)")
            for m in (1.0, 1.05, 1.10, 1.15):
                rs = [r["predicted"] * (m / margin) / r["actual"] for r in after]
                print(f"      {m:5.2f}        x{median(rs):5.2f}              {100 * sum(0.7 <= x <= 1.4 for x in rs) / len(rs):4.0f}%"
                      f"              {100 * sum(0.9 <= x <= 1.1 for x in rs) / len(rs):4.0f}%            "
                      f"{100 * sum(x < 0.9 for x in rs) / len(rs):4.0f}%")
            print()
        record("L3 estimate accuracy", "FAIL" if viol else ("WARN" if problems else "PASS"),
               "; ".join(problems + notes) if (problems or notes) else "n/a")
        print(f"   samples written to {ARGS.csv}")
        ok, bad = ph.st.verify_audit()
        record("audit chain", "PASS" if ok else "FAIL", "intact" if ok else f"broken at {bad}")
    finally:
        tel.stop = True
        ph.close()
        unload_all(ad, settle=0)


try:
    main()
finally:
    print("\n== summary")
    for n, s, _ in RESULTS:
        print(f"  {s:<5} {n}")
    sys.exit(1 if any(s == "FAIL" for _, s, _ in RESULTS) else 0)
