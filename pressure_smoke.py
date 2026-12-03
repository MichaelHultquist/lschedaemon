#!/usr/bin/env python3
"""Real VRAM pressure: two models that each fit on the GPU but cannot be loaded together.

    python3 pressure_smoke.py                    # picks a pair from installed models
    python3 pressure_smoke.py --model-a qwen2.5:14b --model-b mistral-nemo
    python3 pressure_smoke.py --dry-run          # logic check against a fake Ollama

No artificial budget: the ledger uses the real GPU size, so contention is real.

  Q0  choose the pair; each must fit alone, together they must not
  Q1  what does Ollama do ON ITS OWN when B is requested while A is loaded but idle? (baseline, informational)
  Q1b same, but A is mid-generation (the case lsched targets): interrupted, queued, or spilled? (informational)
  Q2  lsched: an interactive job on B preempts a background job on A          (swap latency + speed)
  Q2a reference: the background job alone (for the Q5 cost comparison)
  Q5  (reported with Q2) what preemption cost the background job, vs alone
  Q3  control: same, but the background job can't be preempted -> interactive waits
  Q4  two background jobs queued together -> serialized, no CPU spill
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lsched import inventory as inv_mod
from lsched.adapters.ollama import OllamaAdapter, OllamaError
from smoke_common import OVERHEAD_MB, Phase, Sampler, smi_used, unload_all

ap = argparse.ArgumentParser()
ap.add_argument("--url")
ap.add_argument("--model-a")
ap.add_argument("--model-b")
ap.add_argument("--num-ctx", type=int, default=4096)
ap.add_argument("--dry-run", action="store_true")
ARGS = ap.parse_args()
RESULTS = []


def record(name, status, detail):
    RESULTS.append((name, status, detail))
    print(f"[{status:<4}] {name}: {detail}", flush=True)


def fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


class StreamRun(threading.Thread):
    """One streamed /api/generate call, recording what the client actually experiences."""

    def __init__(self, ad, model, prompt, num_predict):
        super().__init__(daemon=True)
        self.ad, self.model, self.prompt, self.n = ad, model, prompt, num_predict
        self.t_start = self.t_first = self.t_end = None
        self.tokens, self.done, self.reason, self.error = 0, False, None, None

    def run(self):
        self.t_start = time.time()
        try:
            resp = self.ad.open_stream(self.model, self.prompt,
                                       {"num_predict": self.n, "temperature": 0, "num_ctx": ARGS.num_ctx}, timeout=900)
            for line in resp:
                if not line.strip():
                    continue
                o = json.loads(line)
                if o.get("error"):
                    self.error = o["error"]
                    break
                if o.get("response") and self.t_first is None:
                    self.t_first = time.time()
                if o.get("response"):
                    self.tokens += 1
                if o.get("done"):
                    self.done, self.reason = True, o.get("done_reason")
                    break
        except (OllamaError, OSError, ValueError) as e:
            self.error = str(e)
        self.t_end = time.time()


def calibrate(ad, model):
    unload_all(ad)
    t0 = time.time()
    ad.load(model, ARGS.num_ctx, timeout=900)
    load_s = time.time() - t0
    time.sleep(1.0)
    ps = {m["name"]: m for m in ad.ps()}.get(model, {})
    size, vram = ps.get("size", 0) / 1048576, ps.get("size_vram", 0) / 1048576
    return {"size": round(size), "vram": round(vram), "frac": (vram / size) if size else 0, "load_s": load_s}


def main():
    if ARGS.dry_run:
        import fake_ollama
        _, ARGS.url = fake_ollama.start(models={"big-a:14b": 9000, "big-b:12b": 8000, "tiny:1b": 500},
                                        capacity_mb=16384)
        total = 16384
    else:
        inv = inv_mod.detect()
        total = inv.gpus[0].total_mb if inv.gpus else 0
    ad = OllamaAdapter(ARGS.url) if ARGS.url else OllamaAdapter.discover()[0]
    if ad is None or total == 0:
        record("Q0 setup", "FAIL", "no Ollama server or no GPU found")
        return
    os.environ["LSCHED_OLLAMA_URL"] = ad.base
    print(f"== lsched pressure test ({'DRY RUN' if ARGS.dry_run else 'REAL'}); GPU {total} MB; Ollama {ad.base}")

    def full(n):
        return n if (n is None or ":" in n) else n + ":latest"

    # ---- Q0 choose a pair ------------------------------------------------------------
    tags = sorted((t for t in ad.tags() if "embed" not in t["name"]), key=lambda t: -t["size"])
    names = [t["name"] for t in tags if t["size"] / 1048576 <= 0.85 * total]
    wanted = [m for m in (full(ARGS.model_a), full(ARGS.model_b)) if m]
    cands = wanted or names[:4]
    cal = {}
    for m in cands:
        try:
            cal[m] = calibrate(ad, m)
        except OllamaError as e:
            print(f"  could not load {m}: {e}")
    unload_all(ad)
    for m, c in cal.items():
        print(f"  {m:<24} file {c['size']:>6} MB   in VRAM {c['vram']:>6} MB ({100 * c['frac']:.0f}% on GPU)   cold load {c['load_s']:.1f}s")
    fit = {m: c for m, c in cal.items() if c["frac"] >= 0.97 and c["vram"] + OVERHEAD_MB <= 0.92 * total}
    pairs = [(a, b) for a in fit for b in fit if a < b
             and fit[a]["vram"] + fit[b]["vram"] + 2 * OVERHEAD_MB > 0.98 * total]
    if wanted and len(wanted) == 2:
        pairs = [(wanted[0], wanted[1])] if all(m in cal for m in wanted) else []
    if not pairs:
        need = int(0.98 * total)
        record("Q0 choose models", "WARN",
               f"no usable pair. Need two chat models that each load fully on the GPU (<= {int(0.92 * total)} MB) "
               f"yet together exceed ~{need} MB. Calibrated: "
               f"{ {m: c['vram'] for m, c in cal.items()} }. Try e.g.  ollama pull qwen2.5:14b  and  ollama pull mistral-nemo "
               f"(about 9 GB + 7 GB on disk), then re-run.")
        return
    a_name, b_name = min(pairs, key=lambda p: fit.get(p[0], cal[p[0]])["vram"] + fit.get(p[1], cal[p[1]])["vram"])
    A, B = cal[a_name], cal[b_name]
    both = A["vram"] + B["vram"] + 2 * OVERHEAD_MB
    if both > total:
        record("Q0 choose models", "PASS",
               f"A={a_name} ({A['vram']} MB), B={b_name} ({B['vram']} MB): together {both} MB vs GPU {total} MB "
               f"-> cannot co-reside by {both - total} MB; each fits alone")
    else:
        record("Q0 choose models", "WARN",
               f"A={a_name} ({A['vram']} MB) and B={b_name} ({B['vram']} MB) total {both} MB and CAN fit together in "
               f"{total} MB, so the results below will not show real VRAM pressure; pick larger models")

    # ---- Q1 Ollama on its own --------------------------------------------------------
    unload_all(ad)
    smp = Sampler(ad, ARGS.dry_run)
    smp.start()
    ad.load(a_name, ARGS.num_ctx, timeout=900)
    outcome, tps_b, b_frac = "", None, None
    try:
        t0 = time.time()
        r = ad.generate(b_name, "Explain how a transistor works.", num_predict=96, num_ctx=ARGS.num_ctx, timeout=900)
        wall = time.time() - t0
        tps_b = r["eval_count"] / (r["eval_duration"] / 1e9) if r.get("eval_duration") else None
        now = {m["name"]: m for m in ad.ps()}
        b_frac = (now[b_name]["size_vram"] / now[b_name]["size"]) if b_name in now and now[b_name].get("size") else None
        a_left = a_name in now
        outcome = (f"Ollama answered in {wall:.1f}s; A {'still loaded' if a_left else 'was unloaded'}; "
                   f"B {fmt(None if b_frac is None else 100 * b_frac, 0)}% on GPU; B speed {fmt(tps_b)} tok/s")
        if b_frac is not None and b_frac < 0.97:
            outcome += "  <-- B spilled onto the CPU (slow)"
    except OllamaError as e:
        outcome = f"Ollama refused/failed: {e}"
    smp.stop = True
    time.sleep(0.3)
    record("Q1 Ollama unmanaged baseline", "INFO", outcome + f"; GPU peak {smp.peak} MB of {total}")
    unload_all(ad)

    # ---- Q1b Ollama on its own, first model BUSY ----------------------------------------
    # The case lsched targets: A is mid-generation when B is requested. Does Ollama interrupt A,
    # queue B behind A, or spill B to the CPU? (No lsched involved.)
    unload_all(ad)
    smp = Sampler(ad, ARGS.dry_run)
    smp.start()
    ad.load(a_name, ARGS.num_ctx, timeout=900)
    run_a = StreamRun(ad, a_name, "Write a long, detailed essay about the history of computing.", 600)
    run_a.start()
    end = time.time() + 120
    while run_a.tokens < 15 and run_a.is_alive() and time.time() < end:
        time.sleep(0.1)
    if run_a.tokens < 15:
        smp.stop = True
        record("Q1b Ollama unmanaged, A busy", "WARN", f"A never started generating ({run_a.error or 'timeout'})")
    else:
        a_tokens_at_b = run_a.tokens
        t_req = time.time()
        run_b = StreamRun(ad, b_name, "Explain how a transistor works.", 48)
        run_b.start()
        run_b.join(timeout=900)
        run_a.join(timeout=300)
        smp.stop = True
        time.sleep(0.3)
        lat = None if run_b.t_first is None else run_b.t_first - t_req
        a_cut = run_a.error or (not run_a.done)
        a_len = (run_a.t_end - run_a.t_start) if run_a.t_end else None
        b_before_a_done = run_b.t_first is not None and run_a.t_end is not None and run_b.t_first < run_a.t_end
        co = smp.co_resident(a_name, b_name)
        frac = smp.min_gpu_fraction(b_name)
        bits = [f"B first token after {fmt(lat)}s (A had produced {a_tokens_at_b} tokens when B was requested)"]
        if a_cut:
            bits.append(f"A's request was INTERRUPTED after {run_a.tokens} tokens ({run_a.error or 'stream ended without done'})")
        else:
            bits.append(f"A finished normally ({run_a.tokens} tokens, {fmt(a_len)}s total)")
        bits.append("B started while A was still generating" if b_before_a_done else "B waited for A to finish")
        if co:
            bits.append(f"A and B co-resident in {co} samples")
        if frac is not None and frac < 0.97:
            bits.append(f"B ran only {100 * frac:.0f}% on GPU (CPU spill)")
        if run_b.error:
            bits.append(f"B error: {run_b.error}")
        bits.append(f"GPU peak {smp.peak or 'n/a'} MB of {total}")
        Q1B_LAT[0] = lat
        record("Q1b Ollama unmanaged, A busy", "INFO", "; ".join(bits))
    unload_all(ad)

    # ---- Q2a background job ALONE: reference completion time for the Q5 cost comparison -----
    unload_all(ad)
    ph = Phase(ad, ARGS.dry_run, total)
    ph.num_ctx = ARGS.num_ctx
    try:
        j = ph.submit("bg-A-alone", a_name, A["vram"], prompts=12, num_predict=96, cls="background",
                      grace_s=20, preemptible=True)
        ph.drive(ph.finished(j), 900)
        t0, t1 = ph.audit_ts("START", j), ph.audit_ts("END", j)
        if ph.st.get(j).state == "COMPLETED" and None not in (t0, t1):
            BG_ALONE[0] = t1 - t0
            record("Q2a background job alone", "INFO", f"completes in {fmt(BG_ALONE[0])}s (reference for Q5)")
        else:
            record("Q2a background job alone", "WARN", f"job ended {ph.st.get(j).state}; no reference time")
    finally:
        ph.close()

    # ---- Q2 preempt + swap, with latency breakdown ------------------------------------
    def run_contention(preemptible, label):
        unload_all(ad)
        ph = Phase(ad, ARGS.dry_run, total)
        ph.num_ctx = ARGS.num_ctx
        sm = Sampler(ad, ARGS.dry_run)
        sm.start()
        try:
            bg = ph.submit("bg-A", a_name, A["vram"], prompts=12, num_predict=96, cls="background",
                           grace_s=20, preemptible=preemptible)
            ph.drive(lambda: ph.st.get(bg).progress >= 0.2 or ph.st.get(bg).state != "RUNNING", 600)
            if ph.st.get(bg).state != "RUNNING":
                return ph, sm, bg, None, f"{label}: bg ended ({ph.st.get(bg).state}) before the interactive job arrived"
            t_submit = time.time()
            ia = ph.submit("chat-B", b_name, B["vram"], prompts=2, num_predict=48, cls="interactive")
            ph.drive(ph.finished(ia, bg), 1500)
            sm.stop = True
            time.sleep(0.4)
            return ph, sm, bg, ia, None
        except Exception:
            sm.stop = True
            raise

    ph, sm, bg, ia, err = run_contention(True, "Q2")
    try:
        if err:
            record("Q2 preempt + swap under real pressure", "WARN", err)
        else:
            bgj, iaj = ph.st.get(bg), ph.st.get(ia)
            t_sub = ph.audit_ts("SUBMIT", ia)
            t_pre = ph.audit_ts("PREEMPT", bg)
            t_req = ph.audit_ts("REQUEUE", bg)
            t_start = ph.audit_ts("START", ia)
            t_first = ph.first_token_ts(ia)
            problems = []
            if iaj.state != "COMPLETED":
                problems.append(f"interactive {iaj.state} ({iaj.reason})")
            if bgj.state != "COMPLETED" or bgj.requeues < 1:
                problems.append(f"bg {bgj.state}, requeues={bgj.requeues}")
            co = sm.co_resident(a_name, b_name)
            if co:
                problems.append(f"A and B co-resident in {co} samples")
            frac = sm.min_gpu_fraction(b_name)
            if frac is not None and frac < 0.97:
                problems.append(f"B ran only {100 * frac:.0f}% on GPU")
            if sm.peak and sm.peak > total:
                problems.append(f"GPU peak {sm.peak} > {total}")
            if "OLLAMA ERROR" in ph.log(ia) + ph.log(bg):
                problems.append("Ollama error: " + (ph.log(ia) + ph.log(bg))[-300:])
            lat = None if (t_first is None or t_sub is None) else t_first - t_sub
            parts = ""
            if None not in (t_sub, t_pre, t_req, t_start, t_first):
                parts = (f" = {t_pre - t_sub:.1f}s notice + {t_req - t_pre:.1f}s bg checkpoint/exit + "
                         f"{t_start - t_req:.1f}s unload/launch + {t_first - t_start:.1f}s load B + first token")
            tps_ia = ph.tokens_per_s(ia)
            speed = f"; B ran at {fmt(tps_ia)} tok/s" + (f" vs {fmt(tps_b)} unmanaged" if tps_b else "")
            Q2_LAT[0] = lat
            if Q1B_LAT[0] is not None and lat is not None:
                speed += f"; Ollama alone with A busy: {fmt(Q1B_LAT[0])}s"
            record("Q2 preempt + swap under real pressure", "FAIL" if problems else "PASS",
                   "; ".join(problems) if problems else
                   f"interactive latency {fmt(lat)}s{parts}; bg preempted x{bgj.requeues} and resumed; "
                   f"A/B never co-resident; B {100 * (frac or 1):.0f}% on GPU; GPU peak {sm.peak or 'n/a'} MB{speed}")

            # Q5: what did preemption cost the BACKGROUND job?
            b0, b1 = ph.audit_ts("START", bg), ph.audit_ts("END", bg)
            b_restart = ph.audit_ts("START", bg, 1)
            i0, i1 = ph.audit_ts("START", ia), ph.audit_ts("END", ia)
            if BG_ALONE[0] and None not in (b0, b1):
                bg_wall = b1 - b0
                delay = bg_wall - BG_ALONE[0]
                bits = [f"bg finished in {fmt(bg_wall)}s vs {fmt(BG_ALONE[0])}s alone: {delay:+.1f}s ({100 * delay / BG_ALONE[0]:+.0f}%)"]
                held = (i1 - i0) if None not in (i0, i1) else None
                reload_a = None
                if b_restart is not None:
                    ft = [float(l.split()[1]) for l in ph.log(bg).splitlines() if l.startswith("FIRST_TOKEN")]
                    after = [t for t in ft if t > b_restart]
                    reload_a = (min(after) - b_restart) if after else None
                if held is not None:
                    bits.append(f"interactive job held the GPU {fmt(held)}s")
                if reload_a is not None:
                    bits.append(f"reloading A + first token after resume {fmt(reload_a)}s")
                if held is not None and reload_a is not None:
                    bits.append(f"remaining {delay - held - reload_a:+.1f}s = the partial prompt redone after resume plus scheduling gaps")
                bits.append(f"Ollama alone with A busy: A unaffected, but B waited {fmt(Q1B_LAT[0])}s")
                record("Q5 cost to the background job", "INFO", "; ".join(bits))
            ok, bad = ph.st.verify_audit()
            record("audit chain (Q2)", "PASS" if ok else "FAIL", "intact" if ok else f"broken at {bad}")
    finally:
        sm.stop = True
        ph.close()

    # ---- Q3 control: bg not preemptible -> interactive waits ---------------------------
    ph, sm, bg, ia, err = run_contention(False, "Q3")
    try:
        if err:
            record("Q3 control (no preemption)", "WARN", err)
        else:
            iaj, bgj = ph.st.get(ia), ph.st.get(bg)
            t_sub, t_first = ph.audit_ts("SUBMIT", ia), ph.first_token_ts(ia)
            lat = None if (t_first is None or t_sub is None) else t_first - t_sub
            pre = [r for r in ph.st.audit_rows() if r["event"] == "PREEMPT"]
            problems = []
            if iaj.state != "COMPLETED" or bgj.state != "COMPLETED":
                problems.append(f"states ia={iaj.state} bg={bgj.state}")
            if pre:
                problems.append("a preemption happened despite preemptible=False")
            if sm.co_resident(a_name, b_name):
                problems.append("co-resident models")
            if problems:
                record("Q3 control (no preemption)", "FAIL", "; ".join(problems))
            else:
                p = Q2_LAT[0]
                cmp_ = ""
                status = "INFO"
                if p is not None and lat is not None:
                    cmp_ = f"; preemption made the interactive job {lat / p:.1f}x faster to first token ({fmt(p)}s vs {fmt(lat)}s waiting)"
                    status = "PASS" if p < lat else "WARN"
                b0, b1 = ph.audit_ts("START", bg), ph.audit_ts("END", bg)
                bgn = f"; bg finished in {fmt(b1 - b0)}s (alone: {fmt(BG_ALONE[0])}s)" if None not in (b0, b1) else ""
                record("Q3 control (no preemption)", status,
                       f"interactive waited {fmt(lat)}s for the GPU to free up{cmp_}{bgn}")
    finally:
        sm.stop = True
        ph.close()

    # ---- Q4 queued serialization --------------------------------------------------------
    unload_all(ad)
    ph = Phase(ad, ARGS.dry_run, total)
    ph.num_ctx = ARGS.num_ctx
    sm = Sampler(ad, ARGS.dry_run)
    sm.start()
    try:
        j1 = ph.submit("queue-A", a_name, A["vram"], prompts=3, num_predict=48, user="alice")
        j2 = ph.submit("queue-B", b_name, B["vram"], prompts=3, num_predict=48, user="bob")
        waited = ph.drive(lambda: ph.d.live.keys() == {j1} or ph.d.live.keys() == {j2}, 60)
        note = ph.st.get(j2).note if j1 in ph.d.live else ph.st.get(j1).note
        etas = []                                   # (time, predicted s, runner progress %) from the queue note

        def watch():
            for jid in (j1, j2):
                if ph.st.get(jid).state == "PENDING":
                    m = ETA_NOTE.search(ph.st.get(jid).note or "")
                    if m:
                        etas.append((time.time(), float(m.group(1)), float(m.group(2)), bool(m.group(3))))
            return ph.finished(j1, j2)()

        ph.drive(watch, 1200)
        sm.stop = True
        time.sleep(0.4)
        s1, s2 = ph.st.get(j1), ph.st.get(j2)
        problems = []
        if (s1.state, s2.state) != ("COMPLETED", "COMPLETED"):
            problems.append(f"states {s1.state}/{s2.state}")
        if not waited:
            problems.append("both jobs ran at once or neither started")
        if sm.co_resident(a_name, b_name):
            problems.append("models co-resident")
        fb = sm.min_gpu_fraction(b_name)
        if fb is not None and fb < 0.97:
            problems.append(f"B only {100 * fb:.0f}% on GPU")
        t1, t2 = ph.audit_ts("START", j1), ph.audit_ts("START", j2)
        e1 = ph.audit_ts("END", j1)
        if None not in (t1, t2, e1) and t2 < e1:
            problems.append("second job started before the first finished")
        record("Q4 queued serialization", "FAIL" if problems else "PASS",
               "; ".join(problems) if problems else
               f"one job ran while the other waited ('{note}'); no co-residency; B {100 * (fb or 1):.0f}% on GPU; "
               f"speeds A {fmt(ph.tokens_per_s(j1))} / B {fmt(ph.tokens_per_s(j2))} tok/s")
        # progress-based wait estimate vs what actually happened
        first_job, second_job = (j1, j2) if (ph.audit_ts("START", j1) or 0) <= (ph.audit_ts("START", j2) or 0) else (j2, j1)
        t_actual = ph.audit_ts("START", second_job)
        if t_actual and etas:
            levels = {}                                   # progress % -> [(predicted, actual), ...] in time order
            for t, p, g, _r in etas:
                levels.setdefault(int(g // 10) * 10, []).append((p, t_actual - t))   # 10% buckets
            parts = []
            for g, v in sorted(levels.items()):
                (p1, a1), (p2, a2) = v[0], v[-1]
                parts.append(f"{g}-{g + 9}%: predicted ~{p1:.0f}s->~{p2:.0f}s vs actual {a1:.1f}s->{a2:.1f}s")
            ratios = [p / a for v in levels.values() for p, a in v if a >= 1.0]
            worst = f"; worst over/under-estimate (actual >= 1s) x{max(ratios):.1f} / x{min(ratios):.2f}" if ratios else ""
            record("Q4b wait estimate vs actual", "INFO",
                   f"{len(etas)} samples ({sum(1 for e in etas if e[3])} flagged 'rough' = only one progress update so far). "
                   + "; ".join(parts) + worst +
                   ". (Rate is the recent rate between progress updates and counts down between them; "
                   "a GPU that keeps slowing, as in speed_ab, makes long jobs finish later than predicted.)")
        else:
            record("Q4b wait estimate vs actual", "WARN", "no progress-based estimate was observed (job too short or no progress reported)")
    finally:
        sm.stop = True
        ph.close()
    unload_all(ad, settle=0)


import re
ETA_NOTE = re.compile(r"~(\d+)s \(#\d+ is (\d+)% done(, rough)?\)")
Q2_LAT = [None]
Q1B_LAT = [None]
BG_ALONE = [None]
try:
    main()
finally:
    print("\n== summary")
    for n, s, _ in RESULTS:
        print(f"  {s:<5} {n}")
    sys.exit(1 if any(s == "FAIL" for _, s, _ in RESULTS) else 0)
