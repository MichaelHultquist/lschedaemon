"""`lschedaemon report`: summarise the audit log and job table over a period, for judging a real-agents trial.

Reads only. Note that the proxy audits a request admission (REQ_ADMIT) only when it waited more than 1 s, was cold, or evicted
something, so the per-class numbers below describe the *slow or disruptive* requests, not all requests.
"""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from typing import Optional


def _q(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def build_report(store, since_ts: Optional[float] = None) -> dict:
    rows = [r for r in store.audit_rows() if since_ts is None or r["ts"] >= since_ts]
    ev = Counter(r["event"] for r in rows)
    out: dict = {"events": dict(sorted(ev.items())), "rows": len(rows)}
    out["first_ts"] = rows[0]["ts"] if rows else None
    out["last_ts"] = rows[-1]["ts"] if rows else None
    ok, bad = store.verify_audit()
    out["audit_intact"], out["audit_bad_row"] = ok, bad

    waits, cold, evicting = defaultdict(list), Counter(), Counter()
    held = []
    evicted_for = Counter()
    loads, load_models = [], Counter()
    notes = defaultdict(list)
    for r in rows:
        d = json.loads(r["detail"]) if r["detail"] else {}
        e = r["event"]
        if e == "REQ_ADMIT":
            c = d.get("class", "?")
            waits[c].append(float(d.get("wait_s", 0)))
            cold[c] += 1 if d.get("cold") else 0
            evicting[c] += 1 if d.get("evicted") else 0
            if d.get("protect_held_s") is not None:
                held.append(float(d["protect_held_s"]))
        elif e == "MODEL_EVICT":
            evicted_for[d.get("model", "?")] += 1
        elif e in ("MODEL_LOAD", "MODEL_PRELOAD"):
            load_models[d.get("model", "?")] += 1
            if "load_s" in d:
                loads.append(float(d["load_s"]))
        elif e in ("PRELOAD_SKIPPED", "PRELOAD_FAILED", "PRELOAD_WARNING", "PRELOAD_EVICTED", "EVICTION_SUSPECTED", "LEDGER_OVERCOMMIT",
                   "ADAPTER_ERROR", "PREEMPT_TIMEOUT", "MODEL_PARTIAL_OFFLOAD"):
            if len(notes[e]) < 5:
                notes[e].append(d)
    out["requests_slow_or_disruptive"] = {
        c: {"n": len(v), "median_wait_s": round(_q(v, .5), 2), "p90_wait_s": round(_q(v, .9), 2),
            "max_wait_s": round(max(v), 2), "cold": cold[c], "evicted_something": evicting[c]}
        for c, v in sorted(waits.items())}
    if held:
        out["protect_held"] = {"n": len(held), "median_s": round(_q(held, .5), 2), "p90_s": round(_q(held, .9), 2),
                               "max_s": round(max(held), 2), "total_s": round(sum(held), 1)}
    out["model_evictions"] = dict(evicted_for)
    out["model_loads"] = dict(load_models)
    out["median_load_s"] = round(_q(loads, .5), 2) if loads else None
    out["examples"] = dict(notes)

    jobs = [j for j in store.list() if since_ts is None or (j.submit_ts or 0) >= since_ts]
    out["jobs"] = {"total": len(jobs), "by_state": dict(Counter(j.state for j in jobs)),
                   "requeues": sum(j.requeues for j in jobs),
                   "failed": [{"id": j.id, "reason": j.reason, "requeues": j.requeues}
                              for j in jobs if j.state == "FAILED"][:10]}
    return out


def render_report(rep: dict) -> str:
    L = []
    span = (rep["last_ts"] - rep["first_ts"]) / 3600 if rep["first_ts"] else 0
    L.append(f"audit rows: {rep['rows']}  span: {span:.1f} h  chain: "
             + ("intact" if rep["audit_intact"] else f"TAMPERED at row {rep['audit_bad_row']}"))
    ev = rep["events"]
    L.append(f"preempts {ev.get('PREEMPT', 0)}, requeues {ev.get('REQUEUE', 0)}, kills {ev.get('KILL', 0)}, "
             f"preempt timeouts {ev.get('PREEMPT_TIMEOUT', 0)}")
    L.append(f"model loads {sum(rep['model_loads'].values())} (median {rep['median_load_s']} s), "
             f"evictions {sum(rep['model_evictions'].values())}, preloads {ev.get('MODEL_PRELOAD', 0)} "
             f"(skipped {ev.get('PRELOAD_SKIPPED', 0)}, failed {ev.get('PRELOAD_FAILED', 0)}, "
             f"warned {ev.get('PRELOAD_WARNING', 0)}, evicted again {ev.get('PRELOAD_EVICTED', 0)}, "
             f"keep-alive refreshes {ev.get('PRELOAD_REFRESH', 0)})")
    if rep["model_evictions"]:
        L.append("  evicted: " + ", ".join(f"{m} x{n}" for m, n in sorted(rep["model_evictions"].items(), key=lambda kv: -kv[1])))
    L.append("slow or disruptive requests by class (proxy logs only wait > 1 s, cold, or evicting):")
    if not rep["requests_slow_or_disruptive"]:
        L.append("  none")
    for c, s in rep["requests_slow_or_disruptive"].items():
        L.append(f"  {c:12s} n={s['n']:4d} median {s['median_wait_s']} s  p90 {s['p90_wait_s']} s  max {s['max_wait_s']} s  "
                 f"cold {s['cold']}  evicted-something {s['evicted_something']}")
    if rep.get("protect_held"):
        h = rep["protect_held"]
        L.append(f"background requests held while an interactive one was answering: n={h['n']} median {h['median_s']} s  "
                 f"p90 {h['p90_s']} s  max {h['max_s']} s  total {h['total_s']} s")
    j = rep["jobs"]
    L.append(f"jobs: {j['total']} {j['by_state']}  requeues {j['requeues']}")
    for f in j["failed"]:
        L.append(f"  FAILED #{f['id']}: {f['reason']} (requeues {f['requeues']})")
    for k in ("EVICTION_SUSPECTED", "LEDGER_OVERCOMMIT", "ADAPTER_ERROR", "PRELOAD_SKIPPED", "PRELOAD_FAILED", "PRELOAD_WARNING", "PRELOAD_EVICTED", "PREEMPT_TIMEOUT"):
        if rep["examples"].get(k):
            L.append(f"{k} (first {len(rep['examples'][k])} of {rep['events'].get(k, 0)}): "
                     + json.dumps(rep["examples"][k][0], default=str)[:200])
    return "\n".join(L)
