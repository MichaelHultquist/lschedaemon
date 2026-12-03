"""Helpers shared by the Ollama pressure test (kept separate so the already-validated
ollama_smoke.py stays untouched)."""
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from lsched import inventory as inv_mod
from lsched.adapters.ollama import OllamaError
from lsched.calibration import probe_pairs, unload_all  # noqa: F401 - unload_all is re-exported for the test drivers
from lsched.daemon import Daemon
from lsched.policy import Config
from lsched.spec import JobSpec

AGENT = str(ROOT / "examples" / "ollama_agent.py")
OVERHEAD_MB = 150


def smi_used(dry_run):
    if dry_run:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=15).stdout.strip()
        return int(float(out.splitlines()[0]))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class Sampler(threading.Thread):
    """Poll Ollama's /api/ps and nvidia-smi: what is loaded, how much is on the GPU, how high VRAM peaks."""

    def __init__(self, ad, dry_run):
        super().__init__(daemon=True)
        self.ad, self.dry, self.stop = ad, dry_run, False
        self.ps = []          # (ts, {name: (size_mb, vram_mb)})
        self.peak = 0

    def run(self):
        while not self.stop:
            try:
                self.ps.append((time.time(), {m["name"]: (m.get("size", 0) / 1048576, m.get("size_vram", 0) / 1048576)
                                              for m in self.ad.ps()}))
            except OllamaError:
                pass
            u = smi_used(self.dry)
            if u is not None:
                self.peak = max(self.peak, u)
            time.sleep(0.25)

    def co_resident(self, a, b):
        return sum(1 for _, s in self.ps if a in s and b in s)

    def min_gpu_fraction(self, name):
        fr = [v / sz for _, s in self.ps if name in s for sz, v in [s[name]] if sz]
        return min(fr) if fr else None


class Phase:
    def __init__(self, ad, dry_run, total_mb, reconcile_every_s=1.0, vram_reserve_mb=0.0):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        inv = inv_mod.from_sim(f"cpus=4,ram=64000,vram={total_mb}") if dry_run else inv_mod.detect()
        inv.save(self.home / "inventory.json")
        self.d = Daemon(self.home, Config(tick_s=0.2, model_ttl_s=600, model_overhead_mb=OVERHEAD_MB,
                                          reconcile_every_s=reconcile_every_s, vram_reserve_mb=vram_reserve_mb), adapter=ad)
        self.st = self.d.store
        self.num_ctx = 4096

    def submit(self, name, model, mb, prompts=3, num_predict=64, **kw):
        cmd = [sys.executable, AGENT, "--model", model, "--prompts", str(prompts),
               "--num-predict", str(num_predict), "--num-ctx", str(self.num_ctx)]
        return self.st.submit(JobSpec(name=name, command=cmd, ram_mb=kw.pop("ram_mb", 600), model=model,
                                      model_vram_mb=mb, max_wall_s=kw.pop("max_wall_s", 600), **kw))

    def drive(self, cond, timeout=300.0):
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

    def audit_ts(self, event, jid, nth=0):
        rows = [r["ts"] for r in self.st.audit_rows() if r["event"] == event and r["job_id"] == jid]
        return rows[nth] if len(rows) > nth else None

    def first_token_ts(self, jid):
        for l in self.log(jid).splitlines():
            if l.startswith("FIRST_TOKEN"):
                return float(l.split()[1])
        return None

    def tokens_per_s(self, jid):
        ev = ns = 0
        for l in self.log(jid).splitlines():
            if l.startswith("OLLAMA_TOKENS"):
                kv = dict(x.split("=") for x in l.split()[1:])
                ev += int(kv["eval"])
                ns += int(kv.get("eval_ns", 0))
        return None if ns == 0 else ev / (ns / 1e9)

    def close(self):
        self.d.shutdown()
        self.tmp.cleanup()


class Telemetry(threading.Thread):
    """1 Hz nvidia-smi: temperature, SM clock, power, throttle reasons."""
    BASE = ["temperature.gpu", "clocks.sm", "power.draw"]
    # the throttle-reason field was renamed across driver versions; fall back to none
    CANDIDATES = [BASE + ["clocks_throttle_reasons.active"], BASE + ["clocks_event_reasons.active"], BASE]

    def __init__(self, dry):
        super().__init__(daemon=True)
        self.dry, self.stop, self.rows, self.ok, self.fi = dry, False, [], False, 0

    def run(self):
        while not self.stop and not self.dry:
            try:
                pr = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(self.CANDIDATES[self.fi]),
                                     "--format=csv,noheader,nounits", "-i", "0"],
                                    capture_output=True, text=True, timeout=10)
                if pr.returncode != 0 or not pr.stdout.strip():
                    if self.fi < len(self.CANDIDATES) - 1:
                        self.fi += 1
                    time.sleep(0.2)
                    continue
                v = [x.strip() for x in pr.stdout.strip().splitlines()[0].split(",")]
                self.rows.append((time.time(), num(v[0]), num(v[1]), num(v[2]), v[3] if len(v) > 3 else ""))
                self.ok = True
            except (OSError, subprocess.SubprocessError, IndexError):
                pass
            time.sleep(1.0)

    def window(self, t0, t1):
        r = [x for x in self.rows if t0 - 1.0 <= x[0] <= t1 + 1.0]
        if not r:
            return {}
        temps = [x[1] for x in r if x[1] is not None]
        clk = [x[2] for x in r if x[2] is not None]
        pw = [x[3] for x in r if x[3] is not None]
        thr = {x[4] for x in r if x[4] and x[4] not in ("0x0000000000000000", "0x0", "N/A", "[N/A]", "Not Active")}
        return {"temp": mean(temps) if temps else None, "clk": mean(clk) if clk else None,
                "clk_min": min(clk) if clk else None, "power": mean(pw) if pw else None, "throttle": sorted(thr)}


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean(xs):
    return sum(xs) / len(xs)


def mem_available_mb():
    """MemAvailable from /proc/meminfo (page cache counts as available), or None."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


class MemWatch(threading.Thread):
    """Track the lowest MemAvailable and any swap growth: CPU-resident weights live in RAM."""

    def __init__(self, dry=False):
        super().__init__(daemon=True)
        self.dry, self.stop = dry, False
        self.min_avail = self.start_avail = None

    def run(self):
        while not self.stop and not self.dry:
            v = mem_available_mb()
            if v is not None:
                self.start_avail = v if self.start_avail is None else self.start_avail
                self.min_avail = v if self.min_avail is None else min(self.min_avail, v)
            time.sleep(0.5)


def probe_reserve(ad, total, sizes, gpu_models, num_ctx, overhead_mb=OVERHEAD_MB, settle=2.0, both_orders=True):
    """Does Ollama keep each pair of these models resident together? Returns (reserve_mb, report lines).
    The reserve is the older way to make the ledger agree with the server: when Ollama evicts one of a pair although
    the sizes fit, the card is treated as smaller by the shortfall. `lsched.calibration.probe_pairs` returns the
    conflicting pairs themselves, which the ledger can refuse one by one (Ledger.conflicts); this wrapper is kept for
    --legacy-reserve and the older tests. Both load orders are tried by default (see probe_pairs); both_orders=False
    loads each pair once, first model first, which passes a pair that thrashes in the other order."""
    conflicts, lines = probe_pairs(ad, total, sizes, gpu_models, num_ctx, overhead_mb, settle, both_orders)
    reserve = max([c["total_mb"] - c["need_mb"] + 64 for c in conflicts], default=0)
    return reserve, lines
