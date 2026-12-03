"""Calibration: what does this model server really do on this machine?

`lschedaemon calibrate` loads the models you use, alone and in pairs (both load orders), and records
  * each model's real VRAM size (Ollama's /api/ps size_vram at the context size used),
  * which pairs the server does NOT keep resident together although their sizes add up to less than the card
    (measured on a 16 GB laptop: qwen2.5:14b loaded first keeps qwen2.5:7b, but an idle 7B is evicted when the 14B
    is loaded after it). The daemon refuses to place such a pair side by side (Ledger.conflicts).
The result is saved as <home>/calibration.json with a fingerprint of the environment (server version, GPU, driver,
model digests). The daemon compares the fingerprint at start-up and ignores a stale calibration instead of trusting it.
Conflicts it meets at run time are learned and saved next to it (learned_conflicts.json).
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Optional

from .adapters.ollama import OllamaAdapter

CAL_FILE = "calibration.json"
LEARNED_FILE = "learned_conflicts.json"
VERSION = 2          # 2: conflicts carry the load order (directed); a version-1 file is read as symmetric


def unload_all(ad, settle: float = 2.0) -> None:
    for m in ad.ps():
        ad.unload(m["name"])
    end = time.time() + 30
    while ad.ps() and time.time() < end:
        time.sleep(0.3)
    time.sleep(settle)


def _norm(name: str) -> str:
    return name if ":" in name else name + ":latest"


def driver_version() -> Optional[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return out.splitlines()[0].strip() if out else None
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def fingerprint(ad, inv, models, num_ctx: Optional[int] = None) -> dict:
    """What the measurements depend on. The server's own OLLAMA_* settings are not visible from here: recalibrate
    after changing them."""
    digests = {}
    try:
        tags = {_norm(t["name"]): t.get("digest") for t in ad.tags()}
        digests = {_norm(m): tags.get(_norm(m)) for m in models}
    except Exception:  # noqa: BLE001 - a fingerprint with fewer fields is still a fingerprint
        pass
    return {"ollama": ad.version(), "gpus": [[g.name, g.total_mb] for g in inv.gpus],
            "driver": driver_version(), "digests": digests, "num_ctx": num_ctx}


def stale_reasons(cal: dict, current: dict) -> list:
    """Why a saved calibration should not be trusted for the `current` environment ([] = fine)."""
    old, why = cal.get("fingerprint") or {}, []
    if old.get("ollama") != current.get("ollama"):
        why.append(f"server version {old.get('ollama')} -> {current.get('ollama')}")
    if old.get("gpus") != current.get("gpus"):
        why.append("GPU changed")
    if old.get("driver") and current.get("driver") and old["driver"] != current["driver"]:
        why.append(f"driver {old['driver']} -> {current['driver']}")
    for m, d in (old.get("digests") or {}).items():
        now = (current.get("digests") or {}).get(m)
        if d and now and d != now:
            why.append(f"model {m} changed")
    return why


def measure_sizes(ad, models, num_ctx: int, settle: float = 2.0, wait_s: float = 15.0) -> dict:
    """{model: VRAM MB} with each model loaded alone."""
    sizes = {}
    for m in models:
        unload_all(ad, settle=settle)
        reply = ad.load(m, num_ctx, timeout=900)
        x, seen, t0 = None, [], time.time()
        while True:                                  # a listing can lag the load by a moment
            time.sleep(0.5)
            listed = ad.ps()
            seen = [str(y.get("name") or y.get("model")) for y in listed]
            x = {_norm(y.get("name") or y.get("model") or ""): y for y in listed}.get(_norm(m))
            if x is not None or time.time() - t0 >= wait_s:
                break
        if x is None:
            raise RuntimeError(f"{m} is not listed by the server after loading it (waited {wait_s:.0f} s; the server "
                               f"lists {seen or 'nothing'}; its answer to the load request was {str(reply)[:200]!r})")
        sizes[m] = round(x.get("size_vram", 0) / 1048576)
    unload_all(ad, settle=settle)
    return sizes


def probe_pairs(ad, total: int, sizes: dict, models, num_ctx: int, overhead_mb: int = 150,
                settle: float = 2.0, both_orders: bool = True) -> tuple:
    """Does the server keep each pair resident together? Returns (conflicts, report lines).

    Both load orders are tried in full. A conflict is one failing order: {"a", "b", "first", "second", "evicted",
    "need_mb", "total_mb", "directed"}: loading `second` while `first` is resident dropped `evicted`. With
    both_orders=False only one order is tried, so the other is unknown and the entry is not directed (the pair is
    then refused in both orders, the old behaviour)."""
    conflicts, lines = [], []
    ms = [m for m in models if sizes.get(m)]
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            need = sizes[a] + sizes[b] + 2 * overhead_mb
            if need > total:
                lines.append(f"{a} + {b}: {need} MB planned > {total} MB card: cannot be resident together anyway")
                continue
            bad, ok = [], []
            for first, second in (((a, b), (b, a)) if both_orders else ((a, b),)):
                unload_all(ad, settle=settle)
                ad.load(first, num_ctx, timeout=900)
                ad.load(second, num_ctx, timeout=900)
                time.sleep(1.0)
                alive = {_norm(x["name"]) for x in ad.ps()}
                if _norm(first) in alive and _norm(second) in alive:
                    ok.append((first, second))
                    continue
                gone = first if _norm(first) not in alive else second
                bad.append((first, second, gone))
                conflicts.append({"a": a, "b": b, "first": first, "second": second, "evicted": gone,
                                  "need_mb": need, "total_mb": total, "directed": both_orders})
            if not bad:
                lines.append(f"{a} + {b}: kept together" + (" in both load orders" if both_orders else "")
                             + f" ({need} of {total} MB planned)")
            elif both_orders and ok:
                f, s_ = ok[0]
                lines.append(f"{a} + {b}: kept when {f} is loaded first, but NOT when {bad[0][0]} is loaded first "
                             f"(Ollama evicted {bad[0][2]}) although {need} of {total} MB planned; lsched will not load "
                             f"{bad[0][1]} while {bad[0][0]} is resident, the other order is allowed")
            else:
                first, _, gone = bad[0]
                lines.append(f"{a} + {b}: NOT kept together when {first} is loaded first (Ollama evicted {gone}) although "
                             f"{need} of {total} MB planned; lsched will not place them side by side")
    unload_all(ad, settle=settle)
    return conflicts, lines


def calibrate(ad, inv, models, num_ctx: int = 4096, overhead_mb: int = 150, both_orders: bool = True,
              settle: float = 2.0, say=print) -> dict:
    """Measure sizes and probe every pair. The server's GPU must be otherwise idle: everything is unloaded."""
    models = list(dict.fromkeys(models))
    if not inv.gpus:
        raise RuntimeError("no GPU in the inventory: nothing to calibrate")
    total = max(g.total_mb for g in inv.gpus)
    say(f"measuring {len(models)} models alone (context {num_ctx}) ...")
    sizes = measure_sizes(ad, models, num_ctx, settle)
    for m, mb in sizes.items():
        say(f"  {m}: {mb} MB in VRAM")
    say(f"probing pairs ({'both load orders' if both_orders else 'one order'}) ...")
    conflicts, lines = probe_pairs(ad, total, sizes, models, num_ctx, overhead_mb, settle, both_orders)
    for ln in lines:
        say("  " + ln)
    return {"version": VERSION, "created": time.time(), "fingerprint": fingerprint(ad, inv, models, num_ctx),
            "num_ctx": num_ctx, "overhead_mb": overhead_mb, "both_orders": both_orders, "sizes": sizes,
            "conflicts": conflicts, "report": lines}


# -- persistence -------------------------------------------------------------
def save(home, cal: dict) -> Path:
    p = Path(home) / CAL_FILE
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cal, indent=1))
    tmp.replace(p)
    lp = Path(home) / LEARNED_FILE            # a fresh measurement supersedes what was learned before
    if lp.exists():
        lp.unlink()
    return p


def load(home) -> Optional[dict]:
    try:
        return json.loads((Path(home) / CAL_FILE).read_text())
    except (OSError, ValueError):
        return None


def load_learned(home) -> list:
    try:
        return [tuple(x[:2]) for x in json.loads((Path(home) / LEARNED_FILE).read_text())]
    except (OSError, ValueError, TypeError):
        return []


def save_learned(home, pairs: list) -> None:
    p = Path(home) / LEARNED_FILE
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps([[a, b, ts] for a, b, ts in pairs]))
    tmp.replace(p)


def conflict_pairs(cal: Optional[dict]) -> list:
    """(a, b) for a pair refused in both orders, (a, b, newcomer) for one refused only when `newcomer` loads second."""
    out = []
    for c in (cal or {}).get("conflicts", []):
        if c.get("directed") and c.get("second"):
            out.append((c["a"], c["b"], c["second"]))
        else:
            out.append((c["a"], c["b"]))
    return list(dict.fromkeys(out))
