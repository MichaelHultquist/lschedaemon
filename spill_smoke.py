#!/usr/bin/env python3
"""What happens when a model is bigger than the GPU and Ollama runs part of it on the CPU?

    ollama pull qwen2.5:32b                      # ~20 GB; needs a model whose file is larger than your VRAM
    python3 spill_smoke.py                       # picks the largest installed model that cannot fit on the GPU
    python3 spill_smoke.py --spill-model qwen2.5:32b --ref-model qwen2.5:14b
    python3 spill_smoke.py --dry-run             # logic check against a fake Ollama

CPU-resident weights live in system RAM (under WSL: the VM's memory), so the script first checks
MemAvailable and refuses to start if the CPU-resident part would not fit with headroom (--force to skip).

  S0  choose the spill model S (file > GPU) and a reference model R (fits fully); RAM check
  S1  load S: how much really lands on the GPU, cold load time, nvidia-smi vs /api/ps, RAM used
  S2  speed cliff: tokens/s with S (partly on CPU) vs R (fully on GPU)
  S3  admission control: can a job declare S at its real size? (it cannot) what must be declared instead
  S4  lsched runs a real job on S: partial offload audited, ledger vs nvidia-smi, reconciliation events,
      completion time (also the 'alone' reference for S5)
  S6  blind declaration: the job declares S at its FULL size with allow_spill (no calibration); does the
      ledger split it, and does reconcile bring the GPU/CPU split to what Ollama really loaded?
  S8  control: same interactive job against a NON-preemptible spilled job (the wait without preemption)
  S7  the window before reconcile: RAM held for the worst split; a job that fits the real split waits, one that does not never starts
  S5  an interactive job on R preempts that job: interactive latency, cost to the S job (it must reload S)
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lsched import inventory as inv_mod
from lsched.adapters.ollama import OllamaAdapter, OllamaError
from lsched.spec import JobSpec, validate
from smoke_common import MemWatch, Phase, Sampler, mem_available_mb, smi_used, unload_all

ap = argparse.ArgumentParser()
ap.add_argument("--url")
ap.add_argument("--spill-model")
ap.add_argument("--ref-model")
ap.add_argument("--num-ctx", type=int, default=4096)
ap.add_argument("--prompts", type=int, default=4, help="prompts for the S4/S5 jobs (48 tokens each)")
ap.add_argument("--force", action="store_true", help="skip the RAM headroom check")
ap.add_argument("--skip-preempt", action="store_true", help="skip S5")
ap.add_argument("--dry-run", action="store_true")
ARGS = ap.parse_args()
RESULTS = []
HEADROOM_MB = 3000


def record(name, status, detail):
    RESULTS.append((name, status, detail))
    print(f"[{status:<4}] {name}: {detail}", flush=True)


def fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def full(n):
    return n if (n is None or ":" in n) else n + ":latest"


def tps(ad, model, reps=2, n=64):
    out = []
    for _ in range(reps):
        r = ad.generate(model, "Explain how a transistor works.", num_predict=n, num_ctx=ARGS.num_ctx, timeout=900)
        if r.get("eval_duration"):
            out.append(r["eval_count"] / (r["eval_duration"] / 1e9))
    return out


def calibrate(ad, model, timeout):
    unload_all(ad)
    t0 = time.time()
    ad.load(model, ARGS.num_ctx, timeout=timeout)
    load_s = time.time() - t0
    time.sleep(1.5)
    ps = {m["name"]: m for m in ad.ps()}.get(model, {})
    size, vram = ps.get("size", 0) / 1048576, ps.get("size_vram", 0) / 1048576
    return {"size": round(size), "vram": round(vram), "frac": (vram / size) if size else 0.0, "load_s": load_s}


def main():
    if ARGS.dry_run:
        import fake_ollama
        _, ARGS.url = fake_ollama.start(models={"huge:32b": 20000, "mid:14b": 9000, "tiny:1b": 500}, capacity_mb=16384,
                                        frac={"huge:32b": 0.70}, tok_by_model={"huge:32b": 0.12})
        total = 16384
    else:
        inv = inv_mod.detect()
        total = inv.gpus[0].total_mb if inv.gpus else 0
    ad = OllamaAdapter(ARGS.url) if ARGS.url else OllamaAdapter.discover()[0]
    if ad is None or total == 0:
        record("S0 setup", "FAIL", "no Ollama server or no GPU found")
        return
    os.environ["LSCHED_OLLAMA_URL"] = ad.base
    print(f"== lsched CPU-spill test ({'DRY RUN' if ARGS.dry_run else 'REAL'}); GPU {total} MB; Ollama {ad.base}")

    # ---- S0 choose models + RAM check ------------------------------------------------------
    tags = [t for t in ad.tags() if "embed" not in t["name"]]
    sizes = {t["name"]: t["size"] / 1048576 for t in tags}
    spill = full(ARGS.spill_model) or next((n for n, mb in sorted(sizes.items(), key=lambda kv: -kv[1])
                                           if mb > 1.0 * total), None)
    ref = full(ARGS.ref_model) or next((n for n, mb in sorted(sizes.items(), key=lambda kv: -kv[1])
                                       if mb <= 0.85 * total and n != spill), None)
    if spill is None or spill not in sizes:
        record("S0 choose models", "WARN",
               f"no installed model is larger than the GPU ({total} MB); installed: "
               f"{ {n: round(mb) for n, mb in sizes.items()} }. Pull one, e.g.  ollama pull qwen2.5:32b  "
               f"(~20 GB download and disk), then re-run.")
        return
    if ref is None or ref not in sizes:
        record("S0 choose models", "WARN", "no reference model that fits on the GPU is installed (e.g. ollama pull qwen2.5:14b)")
        return
    # calibrated on one real run (RTX 5000 Max-Q 16 GB, qwen2.5:32b): in-memory size ~1.07x the file (KV cache +
    # buffers), and ~86% of the card's memory ends up holding weights. Rough; it only drives the RAM headroom check.
    cpu_part_est = max(0.0, 1.07 * sizes[spill] - 0.86 * total)
    avail = 10 ** 6 if ARGS.dry_run else mem_available_mb()
    need = cpu_part_est + HEADROOM_MB
    ok_ram = avail is None or avail >= need or ARGS.force
    record("S0 choose models", "PASS" if ok_ram else "WARN",
           f"S={spill} ({sizes[spill]:.0f} MB file, larger than the {total} MB GPU), R={ref} ({sizes[ref]:.0f} MB); "
           f"estimated CPU-resident part ~{cpu_part_est:.0f} MB; MemAvailable {avail} MB "
           + ("(enough headroom)" if ok_ram else
              f"-> need ~{need:.0f} MB. Close other programs, raise the WSL memory limit in .wslconfig, or use --force; stopping."))
    if not ok_ram:
        return

    mw = MemWatch(ARGS.dry_run)
    mw.start()
    try:
        # ---- S1 calibrate S ------------------------------------------------------------------
        smi0 = smi_used(ARGS.dry_run)
        unload_all(ad)
        smi_idle = smi_used(ARGS.dry_run)
        avail0 = mem_available_mb()
        S = calibrate(ad, spill, 1800)
        smi1 = smi_used(ARGS.dry_run)
        avail1 = mem_available_mb()
        cpu_mb = S["size"] - S["vram"]
        smi_note = ""
        if smi1 is not None and smi_idle is not None:
            smi_note = f"; nvidia-smi +{smi1 - smi_idle} MB vs /api/ps in-VRAM {S['vram']} MB ({smi1 - smi_idle - S['vram']:+d})"
        ram_note = f"; MemAvailable {avail0} -> {avail1} MB" if avail0 is not None and avail1 is not None else ""
        spilled = S["frac"] < 0.97
        record("S1 load spilled model", "PASS" if spilled else "WARN",
               f"{spill}: total {S['size']} MB, on GPU {S['vram']} MB ({100 * S['frac']:.0f}%), on CPU {cpu_mb} MB; "
               f"cold load {S['load_s']:.1f}s{smi_note}{ram_note}"
               + ("" if spilled else "  <-- it fit entirely: nothing spilled, use a larger model"))
        if not spilled:
            return

        # ---- S2 speed cliff ------------------------------------------------------------------
        sp_t = tps(ad, spill)
        unload_all(ad)
        R = calibrate(ad, ref, 900)
        rf_t = tps(ad, ref)
        s_m, r_m = (sum(sp_t) / len(sp_t) if sp_t else None), (sum(rf_t) / len(rf_t) if rf_t else None)
        record("S2 speed cliff", "INFO",
               f"spilled {spill} ({100 * S['frac']:.0f}% on GPU): {fmt(s_m)} tok/s; fully resident {ref}: {fmt(r_m)} tok/s"
               + (f" -> {r_m / s_m:.1f}x slower with the spill (different model sizes; the point is the order of magnitude)"
                  if s_m and r_m else ""))

        # ---- S3 admission control ----------------------------------------------------------
        invs = inv_mod.from_sim(f"cpus=4,ram=64000,vram={total}") if ARGS.dry_run else inv_mod.detect()
        big = validate(JobSpec(name="x", command=["true"], model=spill, model_vram_mb=S["size"]), invs)
        spl = validate(JobSpec(name="x", command=["true"], model=spill, model_vram_mb=S["size"], allow_spill=True,
                               ram_mb=600), invs)
        small = validate(JobSpec(name="x", command=["true"], model=spill, model_vram_mb=S["vram"],
                                 ram_mb=600 + cpu_mb), invs)
        record("S3 admission control", "INFO",
               f"declaring the model at its full size ({S['size']} MB): "
               f"{'REJECTED: ' + '; '.join(big) if big else 'accepted'}; declaring only the GPU part "
               f"({S['vram']} MB) with the CPU part ({cpu_mb} MB) added to ram_mb: {'REJECTED: ' + '; '.join(small) if small else 'accepted'}; "
               f"full size + allow_spill: {'REJECTED: ' + '; '.join(spl) if spl else 'accepted'}. "
               f"With allow_spill the full size is accepted and the split is done for you (see S6); without it, "
               f"CPU-resident weights are not charged to RAM unless ram_mb says so (nor are they in the agent's RSS).")

        # ---- S4 lsched job on the spilled model (also the 'alone' reference for S5) ------------
        unload_all(ad)
        ph = Phase(ad, ARGS.dry_run, total)
        ph.num_ctx = ARGS.num_ctx
        sm = Sampler(ad, ARGS.dry_run)
        sm.start()
        snaps = []
        try:
            j = ph.submit("spill-job", spill, S["vram"], prompts=ARGS.prompts, num_predict=48, cls="background",
                          ram_mb=600 + cpu_mb, grace_s=30, preemptible=True, max_wall_s=3600)

            def watch():
                jb = ph.st.get(j)
                if jb.state == "RUNNING" and jb.progress >= 0.3 and not snaps:
                    snaps.append((ph.d.ledger.gpu_used(0), smi_used(ARGS.dry_run)))
                return jb.state in ("COMPLETED", "FAILED", "KILLED", "CANCELLED")

            ph.drive(watch, 3600)
            sm.stop = True
            time.sleep(0.4)
            jb = ph.st.get(j)
            ev = ph.st.audit_rows()
            names = [r["event"] for r in ev]
            spill_ev = [r for r in ev if r["event"] == "MODEL_PARTIAL_OFFLOAD"]
            ledger_ev = [r["event"] for r in ev if r["event"].startswith("LEDGER_")]
            t0, t1 = ph.audit_ts("START", j), ph.audit_ts("END", j)
            alone = (t1 - t0) if None not in (t0, t1) else None
            ft = ph.first_token_ts(j)
            problems = []
            if jb.state != "COMPLETED":
                problems.append(f"job {jb.state} ({jb.reason})")
            if not spill_ev:
                problems.append("no MODEL_PARTIAL_OFFLOAD was audited although the model is partly on the CPU")
            if "LEDGER_OVERCOMMIT" in ledger_ev:
                problems.append("ledger flagged an over-commit")
            led_note = ""
            if snaps and snaps[0][1] is not None:
                led_note = (f"; mid-run ledger {snaps[0][0]:.0f} MB vs nvidia-smi {snaps[0][1]} MB "
                            f"({snaps[0][0] - snaps[0][1]:+.0f})")
            elif snaps:
                led_note = f"; mid-run ledger {snaps[0][0]:.0f} MB"
            record("S4 lsched job on the spilled model", "FAIL" if problems else "PASS",
                   "; ".join(problems) if problems else
                   f"completed in {fmt(alone)}s (first token {fmt(None if ft is None or t0 is None else ft - t0)}s after start, "
                   f"includes the cold load); audited MODEL_PARTIAL_OFFLOAD x{len(spill_ev)}; ledger events {ledger_ev or 'none'}; "
                   f"S ran at {fmt(ph.tokens_per_s(j))} tok/s; GPU fraction min {fmt(None if sm.min_gpu_fraction(spill) is None else 100 * sm.min_gpu_fraction(spill), 0)}%"
                   f"{led_note}")
            ok, bad = ph.st.verify_audit()
            record("audit chain (S4)", "PASS" if ok else "FAIL", "intact" if ok else f"broken at {bad}")
        finally:
            sm.stop = True
            ph.close()

        # ---- S6 blind declaration with allow_spill ---------------------------------------------
        # No calibration: declare the model at its FULL size and let the ledger split it and reconcile correct it.
        unload_all(ad)
        ph = Phase(ad, ARGS.dry_run, total)
        ph.num_ctx = ARGS.num_ctx
        snaps6 = []
        try:
            j6 = ph.submit("spill-blind", spill, S["size"], prompts=ARGS.prompts, num_predict=48, cls="background",
                           ram_mb=600, allow_spill=True, grace_s=30, preemptible=True, max_wall_s=3600)
            first = []

            def watch6():
                jb = ph.st.get(j6)
                m = ph.d.ledger.models.get(0, {}).get(spill)
                if m and jb.state == "RUNNING" and not first:
                    first.append((m["mb"], m.get("cpu_mb", 0), ph.d.ledger.ram_used))   # the ledger's initial guess
                if m and jb.state == "RUNNING" and jb.progress >= 0.3 and not snaps6:
                    snaps6.append((m["mb"], m.get("cpu_mb", 0), ph.d.ledger.ram_used,
                                   ph.d.ledger.gpu_used(0), smi_used(ARGS.dry_run)))
                return jb.state in ("COMPLETED", "FAILED", "KILLED", "CANCELLED")

            ph.drive(watch6, 3600)
            time.sleep(0.4)
            jb = ph.st.get(j6)
            ev = ph.st.audit_rows()
            resize = [r for r in ev if r["event"] == "LEDGER_RESIZE"]
            problems = []
            if jb.state != "COMPLETED":
                problems.append(f"job {jb.state} ({jb.reason})")
            if "LEDGER_OVERCOMMIT" in [r["event"] for r in ev]:
                problems.append("ledger flagged an over-commit")
            if snaps6:
                gpu_l, cpu_l, ram_l, used_l, smi_l = snaps6[0]
                if abs(gpu_l - S["vram"]) > 400:
                    problems.append(f"ledger GPU part {gpu_l} MB did not converge to Ollama's {S['vram']} MB")
                if abs(cpu_l - cpu_mb) > 400:
                    problems.append(f"ledger CPU part {cpu_l} MB vs real {cpu_mb} MB")
                held = f" (held {first[0][2]} MB before reconcile)" if first else ""
                note = (f"ledger after reconcile: GPU {gpu_l} MB / CPU {cpu_l} MB (Ollama: {S['vram']} / {cpu_mb}); "
                        f"RAM charged {ram_l} MB{held}" + (f"; GPU used {used_l:.0f} MB vs nvidia-smi {smi_l} MB ({used_l - smi_l:+.0f})"
                                                     if smi_l is not None else ""))
            else:
                problems.append("never saw the model resident while the job was past 30%")
                note = ""
            g0 = f"initial guess GPU {first[0][0]} / CPU {first[0][1]} MB; " if first else ""
            record("S6 blind allow_spill declaration", "FAIL" if problems else "PASS",
                   "; ".join(problems) if problems else
                   f"declared {S['size']} MB with allow_spill, no calibration: {g0}LEDGER_RESIZE x{len(resize)}; {note}")
            ok, bad = ph.st.verify_audit()
            record("audit chain (S6)", "PASS" if ok else "FAIL", "intact" if ok else f"broken at {bad}")
        finally:
            ph.close()

        # ---- S7 the window before reconcile: RAM held for the worst split -------------------------
        unload_all(ad)
        ph = Phase(ad, ARGS.dry_run, total, reconcile_every_s=3600)      # keep the window open on purpose
        ph.num_ctx = ARGS.num_ctx
        try:
            worst = 600 + int(round(S["size"] * 0.5))
            real = 600 + cpu_mb
            total_ram = ph.d.ledger.ram_total
            a_mb = total_ram - real - 300          # fits in reality, not under the worst-case hold
            b_mb = total_ram - real + 300          # does NOT fit in reality, but would under the ledger's optimistic plan
            if a_mb <= 0 or worst - real <= 300:
                record("S7 reconcile window", "WARN",
                       f"cannot size the test jobs: schedulable RAM {total_ram} MB, worst-case hold {worst} MB, real {real} MB")
            else:
                j1 = ph.submit("spill-win", spill, S["size"], prompts=ARGS.prompts, num_predict=48, cls="background",
                               ram_mb=600, allow_spill=True, grace_s=30, preemptible=True, max_wall_s=3600)
                ph.drive(lambda: ph.st.get(j1).state == "RUNNING", 120)
                m = ph.d.ledger.models.get(0, {}).get(spill, {})
                held = ph.d.ledger.ram_used
                was_pending = bool(m.get("pending"))          # snapshot: the record is mutated by reconcile later
                sleeper = [sys.executable, "-c", "import time; time.sleep(4)"]
                ja = ph.st.submit(JobSpec(name="ram-fits-after", command=sleeper, ram_mb=a_mb, cls="background", max_wall_s=120))
                jb = ph.st.submit(JobSpec(name="ram-never-fits", command=sleeper, ram_mb=b_mb, cls="background", max_wall_s=120))
                ph.drive(lambda: False, 6)                                # window open: neither may start
                waited = [ph.st.get(x).state == "PENDING" for x in (ja, jb)]
                ph.d.cfg.reconcile_every_s = 1.0                          # now let reconcile see the model
                ph.drive(lambda: ph.st.get(ja).state in ("RUNNING", "COMPLETED", "FAILED", "KILLED"), 180)
                a_started = ph.st.get(ja).state in ("RUNNING", "COMPLETED")
                ph.drive(lambda: False, 5)
                b_state = ph.st.get(jb).state
                after = ph.d.ledger.ram_used
                problems = []
                if not was_pending:
                    problems.append("model was not marked pending (RAM hold not in effect)")
                if not all(waited):
                    problems.append(f"in the window the {a_mb} MB job {'waited' if waited[0] else 'STARTED'} and the "
                                    f"{b_mb} MB job {'waited' if waited[1] else 'STARTED'}; both should wait")
                if not a_started:
                    problems.append(f"the {a_mb} MB job did not start after reconcile (state {ph.st.get(ja).state})")
                if b_state != "PENDING":
                    problems.append(f"the {b_mb} MB job, which exceeds real free RAM, is {b_state}, not PENDING")
                record("S7 reconcile window", "FAIL" if problems else "PASS",
                       "; ".join(problems) if problems else
                       f"RAM held {held} MB in the window (real need {real} MB). Both jobs waited; after reconcile "
                       f"(hold -> {after} MB) the {a_mb} MB job ran, and the {b_mb} MB job (needs {b_mb + real - total_ram} MB "
                       f"more than exists) stayed queued. By the ledger's planned split it would have fit, so only the worst-case hold kept it out of the window.")
        finally:
            ph.close()

        # ---- S8 control: the same interactive job, but the spilled job is NOT preemptible ----------
        if not ARGS.skip_preempt:
            unload_all(ad)
            ph = Phase(ad, ARGS.dry_run, total)
            ph.num_ctx = ARGS.num_ctx
            try:
                bg = ph.submit("spill-np", spill, S["vram"], prompts=ARGS.prompts, num_predict=48, cls="background",
                               ram_mb=600 + cpu_mb, preemptible=False, max_wall_s=3600)
                ph.drive(lambda: ph.st.get(bg).progress >= 0.25 or ph.st.get(bg).state != "RUNNING", 3600)
                if ph.st.get(bg).state != "RUNNING":
                    record("S8 non-preemptible control", "WARN", f"bg ended ({ph.st.get(bg).state}) before the interactive job arrived")
                else:
                    ia = ph.submit("chat-R-wait", ref, R["vram"], prompts=2, num_predict=48, cls="interactive")
                    t_sub = time.time()
                    notes = []

                    def watch8():
                        n = ph.st.get(ia).note
                        if n and (not notes or notes[-1][1] != n):
                            notes.append((time.time() - t_sub, n))
                        return ph.st.get(ia).state in ("COMPLETED", "FAILED", "KILLED", "CANCELLED")

                    ph.drive(watch8, 3600)
                    ph.drive(ph.finished(bg), 3600)
                    bgj, iaj = ph.st.get(bg), ph.st.get(ia)
                    t_start, t_first = ph.audit_ts("START", ia), ph.audit_ts("START", ia) and ph.first_token_ts(ia)
                    t_sub_a, b_end = ph.audit_ts("SUBMIT", ia), ph.audit_ts("END", bg)
                    problems = []
                    if bgj.requeues:
                        problems.append(f"the non-preemptible job was preempted x{bgj.requeues}")
                    if iaj.state != "COMPLETED" or bgj.state != "COMPLETED":
                        problems.append(f"interactive {iaj.state}, bg {bgj.state}")
                    lat = None if None in (t_first, t_sub_a) else t_first - t_sub_a
                    wait = None if None in (t_start, t_sub_a) else t_start - t_sub_a
                    first_note = notes[0] if notes else None
                    record("S8 non-preemptible control", "FAIL" if problems else "PASS",
                           "; ".join(problems) if problems else
                           f"interactive job waited {fmt(wait)}s for the spilled job to finish (S started "
                           f"{fmt(None if b_end is None or t_sub_a is None else b_end - t_sub_a)}s ahead of its end), first token "
                           f"{fmt(lat)}s after submit; queue note at arrival: {first_note[1] if first_note else 'none'!r}; "
                           f"last note: {notes[-1][1] if notes else 'none'!r}. Compare with the S5 latency above.")
                    ok, bad = ph.st.verify_audit()
                    record("audit chain (S8)", "PASS" if ok else "FAIL", "intact" if ok else f"broken at {bad}")
            finally:
                ph.close()

        # ---- S5 interactive preempts the spilled job -----------------------------------------
        if ARGS.skip_preempt:
            return
        unload_all(ad)
        ph = Phase(ad, ARGS.dry_run, total)
        ph.num_ctx = ARGS.num_ctx
        sm = Sampler(ad, ARGS.dry_run)
        sm.start()
        try:
            bg = ph.submit("spill-bg", spill, S["vram"], prompts=ARGS.prompts, num_predict=48, cls="background",
                           ram_mb=600 + cpu_mb, grace_s=30, preemptible=True, max_wall_s=3600)
            ph.drive(lambda: ph.st.get(bg).progress >= 0.25 or ph.st.get(bg).state != "RUNNING", 3600)
            if ph.st.get(bg).state != "RUNNING":
                record("S5 preempt the spilled job", "WARN", f"bg ended ({ph.st.get(bg).state}) before the interactive job arrived")
                return
            ia = ph.submit("chat-R", ref, R["vram"], prompts=2, num_predict=48, cls="interactive")
            ph.drive(ph.finished(ia, bg), 3600)
            sm.stop = True
            time.sleep(0.4)
            bgj, iaj = ph.st.get(bg), ph.st.get(ia)
            t_sub, t_pre, t_req = ph.audit_ts("SUBMIT", ia), ph.audit_ts("PREEMPT", bg), ph.audit_ts("REQUEUE", bg)
            t_start, t_first = ph.audit_ts("START", ia), ph.first_token_ts(ia)
            b0, b1, b_restart = ph.audit_ts("START", bg), ph.audit_ts("END", bg), ph.audit_ts("START", bg, 1)
            problems = []
            if iaj.state != "COMPLETED":
                problems.append(f"interactive {iaj.state} ({iaj.reason})")
            if bgj.state != "COMPLETED" or bgj.requeues < 1:
                problems.append(f"bg {bgj.state}, requeues={bgj.requeues}")
            co = sm.co_resident(spill, ref)
            if co:
                problems.append(f"S and R co-resident in {co} samples")
            fr = sm.min_gpu_fraction(ref)
            if fr is not None and fr < 0.97:
                problems.append(f"R ran only {100 * fr:.0f}% on GPU")
            if "OLLAMA ERROR" in ph.log(ia) + ph.log(bg):
                problems.append("Ollama error: " + (ph.log(ia) + ph.log(bg))[-300:])
            lat = None if None in (t_first, t_sub) else t_first - t_sub
            parts = ""
            if None not in (t_sub, t_pre, t_req, t_start, t_first):
                parts = (f" = {t_pre - t_sub:.1f}s notice + {t_req - t_pre:.1f}s bg checkpoint/exit + "
                         f"{t_start - t_req:.1f}s unload S/launch + {t_first - t_start:.1f}s load R + first token")
            cost = ""
            if None not in (b0, b1) and alone:
                reload_s = None
                if b_restart is not None:
                    ft = [float(l.split()[1]) for l in ph.log(bg).splitlines() if l.startswith("FIRST_TOKEN")]
                    after = [t for t in ft if t > b_restart]
                    reload_s = (min(after) - b_restart) if after else None
                cost = (f"; spilled job finished in {b1 - b0:.0f}s vs {alone:.0f}s alone ({(b1 - b0) - alone:+.0f}s, "
                        f"{100 * ((b1 - b0) - alone) / alone:+.0f}%), reloading S after resume took {fmt(reload_s)}s")
            record("S5 preempt the spilled job", "FAIL" if problems else "PASS",
                   "; ".join(problems) if problems else
                   f"interactive latency {fmt(lat)}s{parts}; bg preempted x{bgj.requeues} and resumed; S and R never "
                   f"co-resident; R {fmt(None if fr is None else 100 * fr, 0)}% on GPU{cost}")
            ok, bad = ph.st.verify_audit()
            record("audit chain (S5)", "PASS" if ok else "FAIL", "intact" if ok else f"broken at {bad}")
        finally:
            sm.stop = True
            ph.close()
    finally:
        mw.stop = True
        if mw.min_avail is not None:
            record("RAM", "INFO", f"lowest MemAvailable during the test {mw.min_avail} MB (at start {mw.start_avail} MB)")
        try:
            unload_all(ad, settle=0)
        except OllamaError:
            pass


try:
    main()
finally:
    print("\n== summary")
    for n, s, _ in RESULTS:
        print(f"  {s:<5} {n}")
    sys.exit(1 if any(s == "FAIL" for _, s, _ in RESULTS) else 0)
