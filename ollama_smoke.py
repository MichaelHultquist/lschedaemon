#!/usr/bin/env python3
"""Real-model test: lsched scheduling real Ollama models on a real GPU.

    python3 ollama_smoke.py                              # auto-discover Ollama, pick the 2 smallest models
    python3 ollama_smoke.py --model-a llama3.2:3b --model-b qwen2.5:1.5b
    python3 ollama_smoke.py --url http://172.x.x.x:11434
    python3 ollama_smoke.py --dry-run                    # logic check against a fake Ollama (no GPU needed)

  O0  find Ollama and choose models
  O1  calibrate: what does each model REALLY cost in VRAM? (Ollama's /api/ps vs nvidia-smi)
  O2  real token accounting + token-budget kill, and is the server still healthy after?
  O3  two jobs on one model: is the weight copy really shared, and does the ledger match the GPU?
  O4  forced VRAM pressure: interactive job on model B preempts a background job on model A;
      the ledger evicts A -> adapter unloads it -> were A and B ever resident together?
  O5  reconciliation against Ollama's /api/ps:
        a) Ollama drops a model by itself  -> does the ledger notice?
        b) someone loads a model by hand   -> adopted, then evicted when a job needs the room?
        c) a job declares the wrong size   -> does the ledger correct itself?
The ledger charges OVERHEAD_MB per resident model (measured ~135 MB of CUDA context).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lsched import inventory as inv_mod
from lsched.adapters.ollama import OllamaAdapter, OllamaError
from lsched.daemon import Daemon
from lsched.policy import Config
from lsched.spec import JobSpec

ap = argparse.ArgumentParser()
ap.add_argument("--url")
ap.add_argument("--model-a")
ap.add_argument("--model-b")
ap.add_argument("--num-ctx", type=int, default=4096)
ap.add_argument("--dry-run", action="store_true")
ARGS = ap.parse_args()
AGENT = str(ROOT / "examples" / "ollama_agent.py")
RESULTS = []
OVERHEAD_MB = 150      # per resident model; measured +134/+139 (Ollama) and +119 (raw CUDA) MB


def record(name, status, detail):
    RESULTS.append((name, status, detail))
    print(f"[{status:<4}] {name}: {detail}", flush=True)


def smi_used():
    if ARGS.dry_run:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=15).stdout.strip()
        return int(float(out.splitlines()[0]))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class PsSampler(threading.Thread):
    """Record which models Ollama reports loaded, over time."""

    def __init__(self, ad):
        super().__init__(daemon=True)
        self.ad, self.stop, self.samples = ad, False, []

    def run(self):
        while not self.stop:
            try:
                self.samples.append((time.time(), frozenset(m["name"] for m in self.ad.ps())))
            except OllamaError:
                pass
            time.sleep(0.25)


def unload_all(ad, settle=2.0):
    for m in ad.ps():
        ad.unload(m["name"])
    end = time.time() + 20
    while ad.ps() and time.time() < end:
        time.sleep(0.3)
    time.sleep(settle)


class Phase:
    """One Daemon + temp state dir, with the helpers every phase needs."""

    def __init__(self, ad, gpu_budget_mb=None, reconcile_every_s=1.0):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        inv = inv_mod.from_sim("cpus=4,ram=8000,vram=16384") if ARGS.dry_run else inv_mod.detect()
        if gpu_budget_mb:
            inv.gpus = [inv_mod.GPU(0, "budget", int(gpu_budget_mb))]
        inv.save(self.home / "inventory.json")
        self.d = Daemon(self.home, Config(tick_s=0.2, model_ttl_s=600, model_overhead_mb=OVERHEAD_MB,
                                          reconcile_every_s=reconcile_every_s), adapter=ad)
        self.st = self.d.store

    def submit(self, name, model, mb, **kw):
        prompts, npred = kw.pop("prompts", 3), kw.pop("num_predict", 64)
        cmd = [sys.executable, AGENT, "--model", model, "--prompts", str(prompts),
               "--num-predict", str(npred), "--num-ctx", str(ARGS.num_ctx)]
        return self.st.submit(JobSpec(name=name, command=cmd, ram_mb=600, model=model,
                                      model_vram_mb=mb, max_wall_s=kw.pop("max_wall_s", 600), **kw))

    def drive(self, cond, timeout=120.0):
        end = time.time() + timeout
        while time.time() < end:
            self.d.tick()
            if cond():
                return True
            time.sleep(0.15)
        return False

    def finished(self, *ids):
        return lambda: all(self.st.get(i).state in ("COMPLETED", "FAILED", "KILLED", "CANCELLED") for i in ids)

    def log(self, jid):
        p = self.home / "jobs" / str(jid) / "stdout.log"
        return p.read_text() if p.exists() else ""

    def events(self, name):
        return [json.loads(r["detail"]) for r in self.st.audit_rows() if r["event"] == name]

    def models(self):
        return {m["name"]: m for m in self.d.ledger.snapshot()["gpus"][0]["models"]}

    def tokens_in_log(self, jid):
        t = 0
        for l in self.log(jid).splitlines():
            if l.startswith("OLLAMA_TOKENS"):
                kv = dict(x.split("=") for x in l.split()[1:])
                t += int(kv["prompt"]) + int(kv["eval"])
        return t

    def close(self):
        self.d.shutdown()
        self.tmp.cleanup()


def main():
    fake_srv = None
    if ARGS.dry_run:
        import fake_ollama
        fake_srv, url = fake_ollama.start()
        ARGS.url = url
    os.environ.pop("LSCHED_OLLAMA_URL", None)
    print(f"== lsched + Ollama smoke test ({'DRY RUN against fake server' if ARGS.dry_run else 'REAL'})")

    # ---- O0 ---------------------------------------------------------------
    ad, tried = (OllamaAdapter(ARGS.url), [(ARGS.url, "")]) if ARGS.url else OllamaAdapter.discover()
    try:
        ver = ad.version() if ad else None
    except OllamaError as e:
        ad, ver, tried = None, None, tried + [(ARGS.url, str(e))]
    if ad is None:
        record("O0 find Ollama", "FAIL", "not reachable; tried:\n    " + "\n    ".join(f"{u} -> {e}" for u, e in tried) +
               "\n    If Ollama runs on Windows, set OLLAMA_HOST=0.0.0.0 there (and restart it), or enable WSL "
               "mirrored networking, or pass --url.")
        return
    os.environ["LSCHED_OLLAMA_URL"] = ad.base
    tags = [t for t in ad.tags() if "embed" not in t["name"]]
    tags.sort(key=lambda t: t["size"])
    names = [t["name"] for t in tags]
    def full(n):   # Ollama reports 'llama3.2:latest' even if you asked for 'llama3.2'
        return n if (n is None or ":" in n) else n + ":latest"
    a_name = full(ARGS.model_a) or (names[0] if names else None)
    b_name = full(ARGS.model_b) or (next((n for n in names if n != a_name), None))
    record("O0 find Ollama", "PASS" if a_name else "FAIL",
           f"{ad.base} v{ver}; installed={[(t['name'], round(t['size'] / 1048576)) for t in tags]}; "
           f"A={a_name} B={b_name}")
    if not a_name:
        return

    # ---- O1 calibrate -------------------------------------------------------
    cal = {}
    for m in [x for x in (a_name, b_name) if x]:
        unload_all(ad)
        base = smi_used()
        t0 = time.time()
        try:
            ad.load(m, ARGS.num_ctx)
        except OllamaError as e:
            record(f"O1 calibrate {m}", "FAIL", str(e))
            return
        load_s = time.time() - t0
        time.sleep(1.5)
        ps = {x["name"]: x for x in ad.ps()}.get(m, {})
        ps_mb = round(ps.get("size_vram", 0) / 1048576)
        size_mb = round(ps.get("size", 0) / 1048576)
        now = smi_used()
        delta = None if (now is None or base is None) else now - base
        cal[m] = {"ps_mb": ps_mb or size_mb, "size_mb": size_mb, "smi": delta}
        notes = []
        if size_mb and ps_mb < size_mb * 0.95:
            notes.append(f"PARTLY ON CPU: only {ps_mb} of {size_mb} MB in VRAM")
        if delta is not None and ps_mb:
            notes.append(f"nvidia-smi saw +{delta} MB vs Ollama's {ps_mb} MB ({delta - ps_mb:+d} MB, CUDA context etc.)")
        record(f"O1 calibrate {m}", "INFO" if ps_mb else "FAIL",
               f"loaded in {load_s:.1f}s; Ollama reports {ps_mb} MB in VRAM (num_ctx={ARGS.num_ctx}); " + "; ".join(notes))
    unload_all(ad)
    if not all(c["ps_mb"] for c in cal.values()):
        return
    mb = {m: c["ps_mb"] for m, c in cal.items()}

    # ---- O2 real tokens + budget ---------------------------------------------
    ph = Phase(ad)
    try:
        ok = ph.submit("tokens-ok", a_name, mb[a_name], prompts=3, num_predict=48)
        ph.drive(ph.finished(ok), 240)
        j = ph.st.get(ok)
        expect = ph.tokens_in_log(ok)
        if j.state != "COMPLETED":
            record("O2 real token accounting", "FAIL", f"{j.state} {j.reason}\n{ph.log(ok)}")
        elif j.tokens == expect and expect > 0:
            record("O2 real token accounting", "PASS",
                   f"lsched recorded {j.tokens} tokens = sum of the counts Ollama reported per request "
                   f"(checks the heartbeat->daemon plumbing, not an independent measurement)")
        else:
            record("O2 real token accounting", "FAIL", f"lsched={j.tokens} ollama={expect}")

        bud = ph.submit("tokens-budget", a_name, mb[a_name], prompts=5, num_predict=600, max_tokens=120)
        ph.drive(ph.finished(bud), 240)
        j = ph.st.get(bud)
        t0 = time.time()
        try:
            ad.generate(a_name, "Say hi.", num_predict=1, num_ctx=ARGS.num_ctx)
            lat = f"; Ollama answered a new request in {time.time() - t0:.1f}s after the kill"
        except OllamaError as e:
            lat = f"; WARNING server not responding after kill: {e}"
        good = j.state == "KILLED" and (j.reason or "").startswith("tokens")
        record("O2 token budget kill", "PASS" if good else "FAIL",
               f"state={j.state} reason={j.reason}; used {j.tokens} tokens (limit 120){lat}")
    finally:
        ph.close()

    # ---- O3 shared weights ------------------------------------------------------
    unload_all(ad)
    base = smi_used()
    ph = Phase(ad)
    try:
        j1 = ph.submit("share-1", a_name, mb[a_name], prompts=4, num_predict=80, user="alice")
        j2 = ph.submit("share-2", a_name, mb[a_name], prompts=4, num_predict=80, user="bob")
        # both jobs hold their ledger allocation; Ollama may serve them in parallel or one at a time
        both = ph.drive(lambda: ph.d.live.keys() >= {j1, j2} and (ph.st.get(j1).tokens > 0 or ph.st.get(j2).tokens > 0), 120)
        time.sleep(1.0)
        ledger_used = ph.d.ledger.snapshot()["gpus"][0]["used_mb"]
        copies = sum(1 for m in ad.ps() if m["name"] == a_name)
        now = smi_used()
        delta = None if (now is None or base is None) else now - base
        ph.drive(ph.finished(j1, j2), 240)
        states = [ph.st.get(j).state for j in (j1, j2)]
        if not both or states != ["COMPLETED", "COMPLETED"]:
            record("O3 shared weights", "FAIL", f"both running={both} states={states}")
        else:
            resid = None if delta is None else delta - ledger_used
            verdict = copies == 1 and (resid is None or abs(resid) <= 100)
            record("O3 shared weights + overhead", "PASS" if verdict else "FAIL",
                   f"2 jobs, {copies} resident copy of {a_name}; ledger={ledger_used} MB "
                   f"(weights {mb[a_name]} + {OVERHEAD_MB} overhead), GPU delta="
                   f"{'n/a' if delta is None else f'+{delta} MB (ledger off by {resid:+d} MB; was ~-140 before overhead accounting)'}")
    finally:
        ph.close()

    # ---- O4 forced pressure: preempt + evict + unload ---------------------------------
    if not b_name:
        record("O4 preempt + model swap", "SKIP", "needs two installed models")
    else:
        unload_all(ad)
        a_mb, b_mb = mb[a_name], mb[b_name]
        budget = max(a_mb, b_mb) + OVERHEAD_MB + 0.5 * min(a_mb, b_mb)   # each fits alone, never both
        ph = Phase(ad, gpu_budget_mb=budget)
        smp = PsSampler(ad)
        smp.start()
        try:
            bg = ph.submit("bg-" + a_name, a_name, a_mb, prompts=30, num_predict=96, cls="background", grace_s=15)
            ph.drive(lambda: ph.st.get(bg).progress >= 0.1 or ph.st.get(bg).state != "RUNNING", 180)
            if ph.st.get(bg).state != "RUNNING":
                record("O4 preempt + model swap", "WARN",
                       f"bg job ended ({ph.st.get(bg).state}) before the test could interrupt it; "
                       f"rerun with a slower/larger model\n{ph.log(bg)}")
                return
            ia = ph.submit("chat-" + b_name, b_name, b_mb, prompts=2, num_predict=32, cls="interactive")
            done = ph.drive(ph.finished(ia, bg), 420)
            smp.stop = True
            time.sleep(0.4)
            both = [s for _, s in smp.samples if a_name in s and b_name in s]
            ev = [(r["event"], r["job_id"], json.loads(r["detail"])) for r in ph.st.audit_rows()]
            unloaded = [d["model"] for e, _, d in ev if e == "ADAPTER_UNLOAD"]
            ts = {(r["event"], r["job_id"]): r["ts"] for r in ph.st.audit_rows()}
            bgj, iaj = ph.st.get(bg), ph.st.get(ia)
            problems = []
            if not done:
                problems.append("timed out")
            if iaj.state != "COMPLETED":
                problems.append(f"interactive {iaj.state} ({iaj.reason})")
            if bgj.state != "COMPLETED":
                problems.append(f"bg {bgj.state} ({bgj.reason})")
            if bgj.requeues < 1:
                problems.append("bg was never preempted (it finished first?)")
            if a_name not in unloaded:
                problems.append(f"adapter never unloaded {a_name} (unloaded: {unloaded})")
            if both:
                problems.append(f"{len(both)} samples had BOTH models resident in Ollama")
            if ("START", ia) in ts and ("REQUEUE", bg) in ts and ts[("START", ia)] < ts[("REQUEUE", bg)]:
                problems.append("interactive started before bg released the GPU")
            if "OLLAMA ERROR" in ph.log(ia) + ph.log(bg):
                problems.append("a job hit an Ollama error:\n" + ph.log(ia) + ph.log(bg))
            if problems:
                record("O4 preempt + model swap", "FAIL", "; ".join(problems))
            else:
                record("O4 preempt + model swap", "PASS",
                       f"budget {int(budget)} MB (A={a_mb}, B={b_mb}): bg preempted x{bgj.requeues} and resumed "
                       f"(tokens {bgj.tokens}), interactive ran, {a_name} unloaded via Ollama API, "
                       f"never co-resident in {len(smp.samples)} samples")
            ok, bad = ph.st.verify_audit()
            record("audit chain", "PASS" if ok else "FAIL", "intact" if ok else f"broken at {bad}")
        finally:
            smp.stop = True
            ph.close()
    a_mb = mb[a_name]
    b_mb = mb.get(b_name, 0)

    # ---- O5 reconciliation ------------------------------------------------------
    # a) the server drops a model on its own (keep_alive expiry, crash, ...)
    unload_all(ad)
    ph = Phase(ad, reconcile_every_s=0.5)
    try:
        j = ph.submit("warm-a", a_name, mb[a_name], prompts=1, num_predict=16)
        ph.drive(ph.finished(j), 120)
        known = a_name in ph.models()
        ad.unload(a_name)                                   # behind the scheduler's back
        gone = ph.drive(lambda: a_name not in ph.models(), 15)
        record("O5a ledger notices a vanished model", "PASS" if (known and gone) else "FAIL",
               f"ledger had it after the job: {known}; dropped within 15s of Ollama unloading it: {gone}; "
               f"events={[e['model'] for e in ph.events('LEDGER_GONE')]}")
    finally:
        ph.close()

    # b) someone loads a model by hand -> adopted -> evicted when a job needs the room
    if not b_name:
        record("O5b adopt + evict a foreign model", "SKIP", "needs two installed models")
    else:
        unload_all(ad)
        budget = max(a_mb, b_mb) + OVERHEAD_MB + 0.5 * min(a_mb, b_mb)
        ad.load(b_name, ARGS.num_ctx)                       # "a user ran `ollama run` by hand"
        ph = Phase(ad, gpu_budget_mb=budget, reconcile_every_s=0.5)
        try:
            adopted = ph.drive(lambda: b_name in ph.models(), 15)
            info = ph.models().get(b_name, {})
            j = ph.submit("needs-room", a_name, a_mb, prompts=2, num_predict=24)
            ph.drive(ph.finished(j), 180)
            still = [m["name"] for m in ad.ps()]
            unloaded = [e["model"] for e in ph.events("ADAPTER_UNLOAD")]
            problems = []
            if not adopted:
                problems.append("hand-loaded model never adopted")
            elif not info.get("foreign"):
                problems.append("adopted but not marked foreign")
            if ph.st.get(j).state != "COMPLETED":
                problems.append(f"job {ph.st.get(j).state} {ph.st.get(j).reason}")
            if b_name not in unloaded or b_name in still:
                problems.append(f"foreign model not evicted (unloaded={unloaded}, still loaded={still})")
            if ph.events("LEDGER_OVERCOMMIT"):
                problems.append("ledger reported over-commit")
            record("O5b adopt + evict a foreign model", "FAIL" if problems else "PASS",
                   "; ".join(problems) if problems else
                   f"adopted {b_name} ({info.get('mb')} MB, foreign) within 15s; evicted + unloaded it to make room for {a_name}")
        finally:
            ph.close()

    # c) a job declares the wrong size
    unload_all(ad)
    ph = Phase(ad, reconcile_every_s=0.5)
    try:
        wrong = max(64, mb[a_name] // 3)
        j = ph.submit("liar", a_name, wrong, prompts=4, num_predict=64)
        fixed = ph.drive(lambda: abs(ph.models().get(a_name, {}).get("mb", 0) - mb[a_name]) <= 64, 60)
        ev = ph.events("LEDGER_RESIZE")
        ph.drive(ph.finished(j), 180)
        record("O5c ledger corrects a wrong declared size", "PASS" if (fixed and ev) else "FAIL",
               f"declared {wrong} MB, Ollama says ~{mb[a_name]} MB; ledger corrected: {fixed}; "
               f"events={[(e['declared_mb'], e['server_mb']) for e in ev]}")
    finally:
        ph.close()
    unload_all(ad, settle=0)


try:
    main()
finally:
    print("\n== summary")
    for n, s, _ in RESULTS:
        print(f"  {s:<5} {n}")
    sys.exit(1 if any(s == "FAIL" for _, s, _ in RESULTS) else 0)
