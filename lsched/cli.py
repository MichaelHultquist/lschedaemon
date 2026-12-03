"""Command line interface:  python -m lsched <command>"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import sys
import time
from pathlib import Path

from . import calibration
from . import inventory as inv_mod
from .daemon import Daemon
from .policy import Config
from .spec import CLASSES, JobSpec, validate
from .store import Store


def home_of(args) -> Path:
    return Path(args.home or os.environ.get("LSCHED_HOME") or ".lsched").resolve()


def _store(home: Path) -> Store:
    return Store(home / "lsched.db")


def _inv(home: Path):
    return inv_mod.Inventory.load(home / "inventory.json")


# ------------------------------------------------------------------ rendering
def _bar(used, total, width=16) -> str:
    n = 0 if total <= 0 else min(width, round(width * used / total))
    return "[" + "#" * n + "." * (width - n) + "]"


def render_resources(home: Path) -> str:
    try:
        st = json.loads((home / "state.json").read_text())
    except (OSError, ValueError):
        return "(daemon has not written state yet)"
    r = st["resources"]
    lines = [f"CPU  {_bar(r['cpus']['used'], r['cpus']['total'])} {r['cpus']['used']}/{r['cpus']['total']} cores",
             f"RAM  {_bar(r['ram_mb']['used'], r['ram_mb']['total'])} {r['ram_mb']['used']}/{r['ram_mb']['total']} MB"]
    for g in r["gpus"]:
        lines.append(f"GPU{g['index']} {_bar(g['used_mb'], g['total_mb'])} {g['used_mb']}/{g['total_mb']} MB"
                     f"  (jobs {g['job_mb']} MB)")
        for m in g["models"]:
            tag = "  (foreign: loaded outside lsched)" if m.get("foreign") else \
                  ("" if m["refs"] else "  (idle, warm)")
            lines.append(f"       model {m['name']:<14} {m['mb']:>6} MB +{m.get('overhead_mb', 0)} ovh  "
                         f"users={m['refs']}{tag}")
    return "\n".join(lines)


def render_queue(store: Store, now: float, all_jobs=True) -> str:
    rows = ["  ID NAME           USER    CLASS        STATE      PROG  RAM(peak/req)  TOK  RQ  NOTE"]
    for j in store.list():
        s = j.spec
        if not all_jobs and j.state in ("COMPLETED", "FAILED", "KILLED", "CANCELLED"):
            continue
        note = j.reason if j.state not in ("PENDING", "RUNNING") else (j.note or "")
        if j.state == "PENDING" and j.requeues and not j.note:
            note = f"requeued x{j.requeues}"
        rows.append(f"{j.id:>4} {s.name[:14]:<14} {s.user[:7]:<7} {s.cls:<12} {j.state:<10} "
                    f"{j.progress*100:>3.0f}%  {j.peak_ram_mb:>5.0f}/{s.ram_mb:<7} {j.tokens:>4} "
                    f"{j.requeues:>3}  {note or ''}")
    return "\n".join(rows)


def render_timeline(store: Store, limit=None) -> str:
    rows = store.audit_rows()
    if not rows:
        return "(empty)"
    t0 = rows[0]["ts"]
    out = []
    for r in rows[-limit:] if limit else rows:
        d = json.loads(r["detail"])
        short = ", ".join(f"{k}={v}" for k, v in d.items() if k not in ("egress",))
        jid = f"#{r['job_id']}" if r["job_id"] is not None else "-"
        out.append(f"{r['ts']-t0:7.2f}s  {r['event']:<16} {jid:<5} {short}")
    return "\n".join(out)


def render_usage(store: Store, cfg: Config, now: float) -> str:
    u = store.usage(now, cfg.usage_halflife_s)
    tot = sum(u.values()) or 1.0
    lines = ["Fair-share usage (decayed core-equivalent seconds):"]
    for user, v in sorted(u.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {user:<10} {v:>8.1f}  ({100*v/tot:>3.0f}% of recent use)")
    lines.append("\nRight-sizing (finished jobs): requested vs observed")
    for j in store.list(["COMPLETED", "KILLED", "FAILED"]):
        s = j.spec
        if s.ram_mb and j.peak_ram_mb:
            ratio = j.peak_ram_mb / s.ram_mb
            hint = "ok"
            if ratio < 0.5:
                hint = f"over-requested; ~{max(64, int(j.peak_ram_mb*1.3))} MB would do"
            elif ratio > 1.0:
                hint = "exceeded request"
            lines.append(f"  #{j.id:<3} {s.name[:14]:<14} RAM {j.peak_ram_mb:>5.0f}/{s.ram_mb:<5} MB "
                         f"wall {j.run_seconds:>5.1f}/{s.max_wall_s:.0f}s  -> {hint}")
    return "\n".join(lines)


# ------------------------------------------------------------------- commands
def cmd_init(a):
    home = home_of(a)
    home.mkdir(parents=True, exist_ok=True)
    inv = inv_mod.from_sim(a.sim) if a.sim else inv_mod.detect()
    inv.save(home / "inventory.json")
    _store(home)
    print(f"initialised {home}\n  cores={len(inv.cores)} ram={inv.ram_mb}MB "
          f"gpus={[g.total_mb for g in inv.gpus]} sim={inv.sim}")


def _lock(home: Path):
    """One daemon per state directory: two would schedule the same GPU against separate ledgers."""
    f = open(home / "daemon.lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.seek(0)
        sys.exit(f"another lsched daemon already runs for {home} (pid {f.read().strip() or '?'}); stop it first")
    f.seek(0)
    f.truncate()
    f.write(str(os.getpid()))
    f.flush()
    return f


def load_config_file(path) -> tuple:
    """TOML: [run] keys are `lschedaemon run` options (dashes as underscores), [classes] maps a client name (matched
    against X-Lsched-Client / User-Agent) to a class for the proxy. Returns (run defaults, class map)."""
    try:
        import tomllib
    except ImportError:                                  # Python < 3.11: the same parser ships as the `tomli` package
        try:
            import tomli as tomllib
        except ImportError:
            sys.exit("--config needs Python 3.11+, or `pip install tomli` on 3.10")
    try:
        d = tomllib.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        sys.exit(f"cannot read config {path}: {e}")
    run = {k.replace("-", "_"): v for k, v in d.get("run", {}).items()}
    cls = d.get("classes", {})
    bad = {k: v for k, v in cls.items() if v not in CLASSES}
    if bad:
        sys.exit(f"config {path}: [classes] values must be one of {CLASSES}: {bad}")
    return run, cls


def cmd_run(a):
    home = home_of(a)
    lock = _lock(home)                                    # noqa: F841 - held for the life of the process
    class_map = load_config_file(a.config)[1] if a.config else {}
    adapter = None
    if a.ollama:
        from .adapters.ollama import OllamaAdapter
        if a.ollama == "auto":
            adapter, tried = OllamaAdapter.discover()
            if adapter is None:
                sys.exit("could not find Ollama; tried:\n  " + "\n  ".join(f"{u}  -> {e}" for u, e in tried))
        else:
            adapter = OllamaAdapter(a.ollama)
        print(f"Ollama adapter: {adapter.base} (version {adapter.version()})", flush=True)
    if a.proxy_port is not None and adapter is None:
        sys.exit("--proxy-port needs --ollama (the proxy forwards to it)")
    inv = _inv(home)
    overhead = a.model_overhead_mb if a.model_overhead_mb is not None else (0.0 if inv.sim else 150.0)
    ttl = a.model_ttl if a.model_ttl is not None else (300.0 if a.proxy_port is not None else Config.model_ttl_s)
    cfg = Config(tick_s=a.tick, model_overhead_mb=overhead, model_ttl_s=ttl, vram_reserve_mb=a.vram_reserve_mb,
                 reconcile_every_s=None if a.reconcile_every <= 0 else a.reconcile_every,
                 reconcile_adopt=not a.no_adopt,
                 eta_safety=a.eta_safety, eta_min_progress=a.eta_min_progress, eta_window_s=a.eta_window,
                 pause_coresident=a.pause_coresident, min_run_s=a.min_run_s, protect_after_preempts=a.protect_after,
                 preload_refresh_s=a.preload_refresh_s, alert_cmd=a.alert_cmd, alert_wait_s=a.alert_wait_s,
                 audit_retention_days=a.audit_keep_days,
                 learn_conflicts=a.learn_conflicts, watch_external_vram=a.watch_external_vram)
    d = Daemon(home, cfg, backend=a.backend, adapter=adapter)
    print(f"model overhead {overhead:.0f} MB; model TTL {ttl:g}s; reconcile every {a.reconcile_every:g}s "
          f"(adopt foreign models: {not a.no_adopt})", flush=True)
    sizes = _apply_calibration(d, adapter, inv, home)
    if a.proxy_port is not None:
        px = d.start_proxy(adapter.base, a.proxy_host, a.proxy_port, sizes=sizes, hold_s=a.proxy_hold,
                           max_wait_s=a.proxy_max_wait, max_queue_s=a.proxy_max_queue,
                           default_class=a.proxy_class, class_map=class_map,
                           protect_interactive=a.proxy_protect_interactive)
        print(f"request proxy on http://{a.proxy_host}:{px.port} -> {adapter.base}  (point agents here; "
              f"class via header X-Lsched-Class, default {a.proxy_class}; status at /lsched/status)", flush=True)
    if a.preload:
        if adapter is None:
            sys.exit("--preload needs --ollama")
        cal = calibration.load(home) or {}
        known = {calibration._norm(k): v for k, v in (cal.get("sizes") or {}).items()}
        items = []
        for tok in a.preload:
            name, _, mb = tok.partition("=")
            items.append((name, int(mb) if mb else known.get(calibration._norm(name))))
        ctx = a.preload_num_ctx or cal.get("num_ctx") or 4096
        d.preload(items, num_ctx=int(ctx))
        print("preloading, in this order: " + ", ".join(f"{n} ({m} MB)" if m else f"{n} (size from the server)"
                                                        for n, m in items) + f"; num_ctx {ctx}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: setattr(d, "stop", True))
    signal.signal(signal.SIGINT, lambda *_: setattr(d, "stop", True))
    print(f"lsched daemon running (home={home}, backend={a.backend}); Ctrl-C to stop", flush=True)
    d.run(exit_when_idle=a.exit_when_idle)


def _apply_calibration(d, adapter, inv, home) -> dict:
    """Install a saved calibration if it is still valid for this machine. Returns the measured sizes ({} if none)."""
    cal = calibration.load(home)
    if cal is None:
        print("no calibration: model pairs are planned by size alone. Run `lschedaemon calibrate --models ...` once.", flush=True)
        return {}
    if adapter is not None:
        try:
            now_fp = calibration.fingerprint(adapter, inv, list(cal.get("sizes", {})), cal.get("num_ctx"))
            why = calibration.stale_reasons(cal, now_fp)
        except Exception as e:  # noqa: BLE001
            why = [f"cannot verify: {e}"]
        if why:
            d.store.audit("CALIBRATION_STALE", None, {"reasons": why}, time.time())
            print("calibration IGNORED (stale: " + "; ".join(why) + "). Run `lschedaemon calibrate` again.", flush=True)
            return {}
    n = d.set_conflicts(calibration.conflict_pairs(cal))
    learned = len(d.learned)
    d.store.audit("CALIBRATION_LOADED", None, {"conflicts": n, "learned": learned, "models": sorted(cal.get("sizes", {}))},
                  time.time())
    print(f"calibration loaded: {n} conflicting model pair(s)" + (f", {learned} learned at run time" if learned else "")
          + (" (server not checked: no --ollama)" if adapter is None else ""), flush=True)
    return cal.get("sizes", {})


def cmd_calibrate(a):
    from .adapters.ollama import OllamaAdapter
    home = home_of(a)
    inv = _inv(home)
    if _store(home).list(["RUNNING"]):
        sys.exit("jobs are running: calibration unloads every model; try again when the queue is idle")
    if a.ollama in (None, "auto"):
        ad, tried = OllamaAdapter.discover()
        if ad is None:
            sys.exit("could not find Ollama; tried:\n  " + "\n  ".join(f"{u}  -> {e}" for u, e in tried))
    else:
        ad = OllamaAdapter(a.ollama)
    loaded = [m["name"] for m in ad.ps()]
    if loaded and not a.force:
        sys.exit(f"models are loaded ({', '.join(loaded)}); calibration unloads everything. Rerun with --force to proceed.")
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    overhead = a.model_overhead_mb if a.model_overhead_mb is not None else (0.0 if inv.sim else 150.0)
    cal = calibration.calibrate(ad, inv, models, a.num_ctx, int(overhead), both_orders=not a.one_order)
    p = calibration.save(home, cal)
    print(f"saved {p}: {len(cal['conflicts'])} conflicting pair(s). Start (or restart) `lschedaemon run --ollama` to use it.")


def cmd_submit(a):
    home = home_of(a)
    cmd = list(a.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if a.model and not a.model_vram:
        cal = calibration.load(home) or {}
        sz = {calibration._norm(k): v for k, v in cal.get("sizes", {}).items()}.get(calibration._norm(a.model))
        if sz:
            a.model_vram = sz
            print(f"model size {sz} MB from calibration", file=sys.stderr)
    spec = JobSpec(
        name=a.name, command=cmd, user=a.user, cls=a.cls, cpus=a.cpus, ram_mb=a.ram,
        vram_mb=a.vram, model=a.model, model_vram_mb=a.model_vram, allow_spill=a.allow_spill, max_wall_s=a.wall,
        max_tokens=a.max_tokens, max_tool_calls=a.max_tool_calls,
        stuck_after_s=a.stuck, hb_timeout_s=a.hb_timeout, grace_s=a.grace, max_requeues=a.max_requeues,
        priority=a.priority, depends_on=a.after or [], egress=a.egress or [],
        preemptible=a.preemptible)
    errs = validate(spec, _inv(home))
    if errs:
        print("REJECTED by admission control:\n  - " + "\n  - ".join(errs), file=sys.stderr)
        sys.exit(2)
    print(_store(home).submit(spec))


def cmd_queue(a):
    print(render_queue(_store(home_of(a)), time.time()))


def cmd_status(a):
    s = _store(home_of(a))
    j = s.get(a.id)
    if not j:
        sys.exit(f"no such job {a.id}")
    d = {k: v for k, v in j.__dict__.items() if k != "spec"}
    print(json.dumps({"spec": json.loads(j.spec.to_json()), **d}, indent=2, default=str))


def cmd_cancel(a):
    print("cancel requested" if _store(home_of(a)).request_cancel(a.id) else "job not active")


def cmd_usage(a):
    print(render_usage(_store(home_of(a)), Config(), time.time()))


def cmd_top(a):
    h = home_of(a)
    print(render_resources(h), "\n", render_queue(_store(h), time.time()), sep="")


def cmd_audit(a):
    print(render_timeline(_store(home_of(a)), a.last))


def cmd_report(a):
    from .report import build_report, render_report
    rep = build_report(_store(home_of(a)), time.time() - a.since * 3600 if a.since else None)
    print(json.dumps(rep, indent=1, default=str) if a.json else render_report(rep))


def cmd_control(a):
    st = _store(home_of(a))
    mode = {"pause": "pause", "drain": "drain", "resume": ""}[a.cmd]
    st.set_meta("control", mode or None)
    print({"pause": "paused: running work continues, nothing new is admitted (lschedaemon resume to undo)",
           "drain": "draining: new requests get 503, the daemon exits when current work has finished",
           "resume": "resumed"}[a.cmd])


def cmd_tune(a):
    import json as _json
    st = _store(home_of(a))
    vals = {k: v for k, v in (("hold_s", a.proxy_hold), ("max_wait_s", a.proxy_max_wait),
                              ("max_queue_s", a.proxy_max_queue)) if v is not None}
    if a.proxy_protect_interactive is not None:
        vals["protect_interactive"] = a.proxy_protect_interactive == "on"
    if a.reset:
        st.set_meta("tune", None)
        print("cleared: the daemon keeps its start-up values after its next restart (settings already applied stay until then)")
        return
    if not vals:
        print("current:", st.get_meta("tune") or "(nothing set: the daemon keeps its start-up values)")
        return
    cur = _json.loads(st.get_meta("tune") or "{}")
    cur.update(vals)
    st.set_meta("tune", _json.dumps(cur))
    print("will apply within a tick:", _json.dumps(cur))


def cmd_audit_prune(a):
    st = _store(home_of(a))
    n = st.prune_audit(time.time() - a.keep_days * 86400.0, None if a.no_archive else home_of(a) / "audit-archive")
    ok, bad = st.verify_audit()
    print(f"removed {n} audit row(s) older than {a.keep_days:g} days"
          + ("" if a.no_archive else f" (archived in {home_of(a) / 'audit-archive'})") + f"; chain {'intact' if ok else 'BROKEN at row %s' % bad}")
    sys.exit(0 if ok else 1)


def cmd_health(a):
    import http.client
    import json as _json
    from urllib.parse import urlparse
    u = urlparse(a.url)
    try:
        c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=5)
        c.request("GET", "/lsched/health")
        r = c.getresponse()
        body = r.read().decode()
        print(body)
        sys.exit(0 if r.status == 200 and _json.loads(body).get("ok") else 1)
    except (OSError, ValueError) as e:
        print(_json.dumps({"ok": False, "error": str(e)}))
        sys.exit(1)


def cmd_verify(a):
    ok, bad = _store(home_of(a)).verify_audit()
    print("audit log intact" if ok else f"AUDIT LOG TAMPERED at row {bad}")
    sys.exit(0 if ok else 1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="lschedaemon", description=__doc__)
    p.add_argument("--home", help="state directory (default $LSCHED_HOME or ./.lsched)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="detect hardware (or --sim) and create state")
    s.add_argument("--sim", help="e.g. cpus=6,ram=6000,vram=12000")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("run", help="run the scheduler daemon")
    s.add_argument("--tick", type=float, default=0.25)
    s.add_argument("--backend", choices=["process", "systemd"], default="process")
    s.add_argument("--exit-when-idle", type=float, default=None, metavar="SECS")
    s.add_argument("--model-overhead-mb", type=float, default=None,
                   help="VRAM charged per resident model on top of weights (default 150 on real GPUs, 0 if simulated)")
    s.add_argument("--reconcile-every", type=float, default=5.0, metavar="SECS",
                   help="compare the ledger with the model server this often (0 = never)")
    s.add_argument("--eta-safety", type=float, default=Config.eta_safety,
                   help="multiply progress-based wait estimates by this (1.0 = unpadded)")
    s.add_argument("--eta-min-progress", type=float, default=Config.eta_min_progress,
                   help="progress a job must report before its rate is trusted for estimates")
    s.add_argument("--eta-window", type=float, default=Config.eta_window_s, metavar="SECS",
                   help="rate window for wait estimates")
    s.add_argument("--no-adopt", action="store_true",
                   help="do not adopt models that were loaded outside the scheduler")
    s.add_argument("--pause-coresident", action="store_true",
                   help="while an interactive model job runs, freeze (SIGSTOP) lower-class model jobs on the same GPU, thaw them after")
    s.add_argument("--ollama", nargs="?", const="auto", metavar="URL",
                   help="unload models in Ollama when the ledger evicts them (auto-discovers if no URL)")
    s.add_argument("--config", metavar="FILE", help="TOML file: [run] sets these options, [classes] maps client names to classes")
    s.add_argument("--model-ttl", type=float, default=None, metavar="SECS",
                   help="unload a model nobody has used for this long (default 30; 300 with the proxy)")
    s.add_argument("--vram-reserve-mb", type=float, default=0.0,
                   help="VRAM never planned on (manual; `lschedaemon calibrate` finds conflicting pairs, which is finer)")
    s.add_argument("--min-run-s", type=float, default=0.0,
                   help="a job is not preempted until it has run this long in its current attempt (anti-thrash; 0 = off)")
    s.add_argument("--protect-after", type=int, default=0, metavar="N",
                   help="a job that has been preempted N times is no longer a victim (0 = off)")
    s.add_argument("--alert-cmd", metavar="CMD", help="run CMD on an alert (slow request, model server unreachable, "
                   "audit chain broken); kind and JSON detail arrive as LSCHED_ALERT_KIND / LSCHED_ALERT_JSON")
    s.add_argument("--alert-wait-s", type=float, default=300.0, metavar="SECS",
                   help="a request that waited this long raises a slow_request alert (default 300)")
    s.add_argument("--audit-keep-days", type=float, default=30.0, metavar="DAYS",
                   help="archive and remove audit rows older than this, hourly (default 30; 0 = keep everything)")
    s.add_argument("--learn-conflicts", action="store_true",
                   help="learn model-pair conflicts from evictions seen at run time (off: it can blame an innocent small model; "
                        "without it such evictions are only audited as EVICTION_SUSPECTED)")
    s.add_argument("--watch-external-vram", action="store_true",
                   help="treat VRAM used by other programs (nvidia-smi minus the model server's models) as unavailable [not validated]")
    s.add_argument("--preload", nargs="+", metavar="MODEL[=MB]", default=None,
                   help="load these models at start-up, in this order (big model first: a 14B loaded after an idle 7B drops the 7B). "
                        "MB comes from the calibration when omitted. Pinned: no idle TTL, evicted last. Needs --ollama")
    s.add_argument("--preload-refresh-s", type=float, default=60.0, metavar="SECS",
                   help="how often preloaded models get keep_alive re-asserted and are reloaded if lost (0 = off)")
    s.add_argument("--preload-num-ctx", type=int, default=None, metavar="N",
                   help="context size to load with; must equal what the agents use (default: the calibration's, else 4096)")
    s.add_argument("--proxy-port", type=int, default=None, metavar="PORT",
                   help="also serve an Ollama-compatible request proxy (needs --ollama); agents just change their base URL")
    s.add_argument("--proxy-host", default="127.0.0.1")
    s.add_argument("--proxy-class", choices=CLASSES, default="service", help="class of requests without X-Lsched-Class")
    s.add_argument("--proxy-hold", type=float, default=5.0, metavar="SECS",
                   help="an idle model a higher class used this recently is not evicted for a lower-class request")
    s.add_argument("--proxy-max-wait", type=float, default=120.0, metavar="SECS",
                   help="a request that has waited this long is served first (no starvation)")
    s.add_argument("--proxy-max-queue", type=float, default=600.0, metavar="SECS",
                   help="a request still queued after this long gets 503 Retry-After")
    s.add_argument("--proxy-protect-interactive", action="store_true",
                   help="while an interactive request is being answered, new background requests wait (at most "
                        "--proxy-max-wait): a chat answer runs ~3x faster when it does not share the GPU with batch work")
    s.set_defaults(fn=cmd_run)
    run_parser = s

    s = sub.add_parser("calibrate", help="measure model sizes and which model pairs the server keeps resident together")
    s.add_argument("--models", required=True, help="comma-separated model names you use")
    s.add_argument("--num-ctx", type=int, default=4096)
    s.add_argument("--ollama", nargs="?", const="auto", default="auto", metavar="URL")
    s.add_argument("--model-overhead-mb", type=float, default=None)
    s.add_argument("--one-order", action="store_true", help="load each pair once (faster; misses order-dependent eviction)")
    s.add_argument("--force", action="store_true", help="proceed although models are loaded (they are unloaded)")
    s.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser("submit", help="submit a job: lschedaemon submit [opts] -- cmd args...")
    s.add_argument("--name", required=True)
    s.add_argument("--user", default=os.environ.get("USER", "default"))
    s.add_argument("--class", dest="cls", choices=CLASSES, default="background")
    s.add_argument("--cpus", type=int, default=1)
    s.add_argument("--ram", type=int, default=256, help="MB")
    s.add_argument("--vram", type=int, default=0, help="per-job GPU MB")
    s.add_argument("--model")
    s.add_argument("--model-vram", type=int, default=0, help="weights MB (shared)")
    s.add_argument("--allow-spill", action="store_true",
                   help="--model-vram is the TOTAL size; the part that does not fit on the GPU may live in RAM")
    s.add_argument("--wall", type=float, default=3600, help="wall-clock limit, s")
    s.add_argument("--max-tokens", type=int)
    s.add_argument("--max-tool-calls", type=int)
    s.add_argument("--stuck", type=float, help="kill after N s without progress")
    s.add_argument("--hb-timeout", type=float, help="kill after N s without heartbeat")
    s.add_argument("--grace", type=float, default=5, help="checkpoint time on preempt, s")
    s.add_argument("--max-requeues", type=int, default=3,
                   help="preemptions after which the job is marked FAILED instead of requeued (each preemption counts); "
                        "raise it for background jobs that interactive requests will preempt often")
    s.add_argument("--priority", type=int, default=0)
    s.add_argument("--after", type=int, nargs="*", help="job ids that must complete first")
    s.add_argument("--egress", nargs="*", help="allowed hosts (recorded/exported, not enforced)")
    s.add_argument("--preemptible", action=argparse.BooleanOptionalAction, default=None)
    s.add_argument("command", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_submit)

    for name, fn, h in (("queue", cmd_queue, "show all jobs"),
                        ("usage", cmd_usage, "fair-share usage + right-sizing hints"),
                        ("top", cmd_top, "resources + queue"),
                        ("verify", cmd_verify, "verify the audit hash chain")):
        sub.add_parser(name, help=h).set_defaults(fn=fn)
    s = sub.add_parser("status", help="full detail for one job")
    s.add_argument("id", type=int)
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("cancel", help="cancel a job")
    s.add_argument("id", type=int)
    s.set_defaults(fn=cmd_cancel)
    for name, h in (("pause", "stop admitting new requests/jobs (running work continues)"),
                    ("resume", "undo pause/drain"),
                    ("drain", "refuse new requests (503) and exit once current work has finished, for a restart")):
        s = sub.add_parser(name, help=h)
        s.set_defaults(fn=cmd_control, cmd=name)
    s = sub.add_parser("tune", help="change the proxy's hold / max-wait / max-queue of the running daemon")
    s.add_argument("--proxy-hold", type=float, metavar="SECS")
    s.add_argument("--proxy-max-wait", type=float, metavar="SECS")
    s.add_argument("--proxy-max-queue", type=float, metavar="SECS")
    s.add_argument("--proxy-protect-interactive", choices=["on", "off"],
                   help="turn the interactive protection on or off without restarting")
    s.add_argument("--reset", action="store_true", help="forget saved settings: the next daemon start uses its flags only")
    s.set_defaults(fn=cmd_tune)
    s = sub.add_parser("audit-prune", help="archive and remove audit rows older than N days (the chain stays verifiable)")
    s.add_argument("--keep-days", type=float, required=True)
    s.add_argument("--no-archive", action="store_true", help="delete without writing <home>/audit-archive/*.jsonl.gz")
    s.set_defaults(fn=cmd_audit_prune)
    s = sub.add_parser("health", help="ask a running daemon's proxy if it is healthy (exit 0 = yes)")
    s.add_argument("--url", default="http://127.0.0.1:11435")
    s.set_defaults(fn=cmd_health)
    s = sub.add_parser("audit", help="print the audit timeline")
    s.add_argument("--last", type=int)
    s.set_defaults(fn=cmd_audit)
    s = sub.add_parser("report", help="summarise the audit log and jobs (for a real-agents trial)")
    s.add_argument("--since", type=float, metavar="HOURS", help="only the last N hours")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_report)

    raw = list(sys.argv[1:] if argv is None else argv)
    if "--config" in raw and raw.index("--config") + 1 < len(raw):         # file values become defaults; flags still win
        run_defaults, _ = load_config_file(raw[raw.index("--config") + 1])
        unknown = [k for k in run_defaults if not any(act.dest == k for act in run_parser._actions)]
        if unknown:
            sys.exit(f"config: unknown [run] option(s): {', '.join(unknown)}")
        run_parser.set_defaults(**run_defaults)
    a = p.parse_args(raw)
    a.fn(a)


if __name__ == "__main__":
    main()
