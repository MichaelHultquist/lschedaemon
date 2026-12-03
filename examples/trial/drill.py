#!/usr/bin/env python3
"""Scripted failure drill for lsched: runs unattended, needs no help from you. Standard library only.

It starts its OWN daemon (so stop the one in your terminal first) and the workday agents (with a scripted chat user), lets
traffic flow, then breaks things on purpose and checks what lsched did:

  A  drain        `lschedaemon drain` while requests are in flight -> new requests get 503, in-flight ones finish, daemon exits 0
  B  kill -9      the daemon is killed mid-traffic and restarted -> same home, audit chain intact, agents carry on
  C  outage       (optional, --with-outage) Ollama is stopped for a while and started again -> proxy reports it, then recovers

Each check ends PASS, FAIL or OBSERVED (a measurement with no pass/fail line, e.g. how long health took to turn red). The result
is printed and written to OUT/drill-report.txt and OUT/drill-report.json. Exit code 1 if anything FAILED.

    cd ~/projects/lsched-poc
    nohup python3 examples/trial/drill.py --out ~/lsched-trial/drill1 --with-outage > ~/lsched-trial/drill1.log 2>&1 &
"""
import argparse
import http.client
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXPECTED_DURING_BREAK = re.compile(r"HTTP 503|refused|Errno 111|Connection reset|Remote end closed|Broken pipe|timed out|"
                                   r"unfinished after|Errno 104|Errno 32|BadStatusLine|IncompleteRead|HTTP 502|upstream", re.I)
CUT_OFF = re.compile(r"IncompleteRead|Remote end closed|Connection reset|Errno 104|Errno 32|Broken pipe", re.I)


class Drill:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.home = Path(a.home).expanduser()
        self.px = urlparse(f"http://127.0.0.1:{a.proxy_port}")
        self.ollama_url = a.ollama if a.ollama.startswith("http") else "http://127.0.0.1:11434"
        self.results = []                    # (phase, name, verdict, detail)
        self.daemon = None
        self.agents = None
        self.t = dict(warmup=a.warmup, drain_wait=a.drain_wait, health_wait=a.health_wait, resume_wait=a.resume_wait,
                      outage_s=a.outage_s)

    # -- plumbing -------------------------------------------------------------------------------------------------
    def say(self, msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def record(self, phase, name, verdict, detail=""):
        self.results.append((phase, name, verdict, detail))
        self.say(f"{verdict:8} {phase}: {name}" + (f"  ({detail})" if detail else ""))

    def lsched(self, *args, timeout=120):
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        r = subprocess.run([sys.executable, "-m", "lsched", "--home", str(self.home), *args], capture_output=True, text=True,
                           timeout=timeout, env=env, cwd=str(ROOT))
        return r.returncode, (r.stdout or "") + (r.stderr or "")

    def http(self, method, path, body=None, headers=None, host=None, timeout=15):
        """-> (status or None, headers dict, text). Never raises."""
        host, port = host or (self.px.hostname, self.px.port)
        try:
            c = http.client.HTTPConnection(host, port, timeout=timeout)
            c.request(method, path, body=json.dumps(body) if body is not None else None,
                      headers={"Content-Type": "application/json", **(headers or {})})
            r = c.getresponse()
            text = r.read().decode("utf-8", "replace")
            return r.status, dict(r.getheaders()), text
        except (OSError, http.client.HTTPException) as e:
            return None, {}, f"{type(e).__name__}: {e}"

    def health(self):
        st, _, text = self.http("GET", "/lsched/health", timeout=5)
        try:
            return st, json.loads(text)
        except ValueError:
            return st, {}

    def status(self):
        st, _, text = self.http("GET", "/lsched/status", timeout=5)
        try:
            return json.loads(text) if st == 200 else {}
        except ValueError:
            return {}

    def wait_for(self, cond, seconds, every=1.0):
        end = time.time() + seconds
        while time.time() < end:
            v = cond()
            if v:
                return v
            time.sleep(every)
        return cond()

    # -- daemon and agents -------------------------------------------------------------------------------------------
    def start_daemon(self):
        cmd = [sys.executable, "-m", "lsched", "--home", str(self.home), "run", "--ollama", self.a.ollama,
               "--proxy-port", str(self.a.proxy_port), "--proxy-class", "interactive", "--proxy-hold", str(self.a.proxy_hold),
               "--min-run-s", "20", "--protect-after", "3", "--tick", str(self.a.tick)]
        log = open(self.out / "daemon.log", "a")
        log.write(f"\n--- start {time.strftime('%H:%M:%S')}: {' '.join(shlex.quote(c) for c in cmd)}\n")
        log.flush()
        self.daemon = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT), start_new_session=True,
                                       env={**os.environ, "PYTHONPATH": str(ROOT)})
        ok = self.wait_for(lambda: self.health()[0] == 200 and self.health()[1].get("ok"), self.t["health_wait"])
        return bool(ok)

    def start_agents(self):
        run_dir = self.out / "agents"
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(HERE / "workday.py"), self.a.agents_config, "--root", str(self.out / "root"),
               "--out", str(run_dir), "--base-url", f"http://127.0.0.1:{self.a.proxy_port}", "--duration", "0"]
        self.agents = subprocess.Popen(cmd, stdout=open(self.out / "agents.log", "a"), stderr=subprocess.STDOUT,
                                       start_new_session=True)

    def rows(self):
        out = []
        for f in (self.out / "agents").glob("*.jsonl"):
            for line in f.read_text().splitlines():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
        return out

    def ok_since(self, t0):
        """Successful agent calls (by agent name) that finished after t0."""
        res = {}
        for r in self.rows():
            if r.get("ts", 0) > t0 and not r.get("error"):
                res[r["agent"]] = res.get(r["agent"], 0) + 1
        return res

    def resumed(self, t0):
        want = {a for a in ("triage", "analyst", "reviewer", "chat") if a in self._agent_names()}
        return want and want <= set(self.ok_since(t0))

    def _agent_names(self):
        cfg = json.loads(Path(self.a.agents_config).read_text())
        return {x["name"] for x in cfg["agents"] if x.get("enabled", True) and x.get("role") != "feeder"}

    def wait_inflight(self, seconds=45):
        s = self.wait_for(lambda: (self.status().get("inflight") or None), seconds, every=0.5)
        return len(s) if s else 0

    # -- phases -------------------------------------------------------------------------------------------------------
    def preflight(self):
        if self.health()[0] is not None:
            self.say(f"something already answers on port {self.a.proxy_port}: stop your lsched daemon (Ctrl-C in its terminal) "
                     "and any workday.py first, then run the drill again")
            return False
        st, _, text = self._ollama_get("/api/tags")
        if st != 200:
            self.say(f"Ollama does not answer at {self.ollama_url} ({text[:100]})")
            return False
        have = {m.get("name") for m in (json.loads(text).get("models") or [])}
        need = {x["model"] for x in json.loads(Path(self.a.agents_config).read_text())["agents"]
                if x.get("enabled", True) and x.get("model")}
        missing = [m for m in need if m not in have and f"{m}:latest" not in have]
        if missing:
            self.say(f"models not pulled: {missing}")
            return False
        if (self.out / "agents").exists() and list((self.out / "agents").glob("*.jsonl")):
            self.say(f"{self.out} already has a drill; use a new --out folder")
            return False
        docs = self.out / "root" / "docs"
        docs.mkdir(parents=True, exist_ok=True)
        src = Path(self.a.docs).expanduser()
        for f in list(src.rglob("*.py")) + list(src.rglob("*.md")) + list(src.rglob("*.txt")):
            if not any(x.startswith(".") or x == "__pycache__" for x in f.relative_to(src).parts):
                (docs / f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
                (docs / f.relative_to(src)).write_bytes(f.read_bytes())
        if not any(docs.rglob("*.py")):
            self.say(f"no .py files to read in {src}: the analyst and reviewer need some (use --docs DIR)")
            return False
        return True

    def _ollama_get(self, path):
        u = urlparse(self.ollama_url)
        try:
            c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=10)
            c.request("GET", path)
            r = c.getresponse()
            return r.status, {}, r.read().decode("utf-8", "replace")
        except (OSError, http.client.HTTPException) as e:
            return None, {}, f"{type(e).__name__}: {e}"

    def probe_body(self):
        cfg = json.loads(Path(self.a.agents_config).read_text())
        m = next(x["model"] for x in cfg["agents"] if x.get("model"))
        return {"model": m, "messages": [{"role": "user", "content": "hi"}], "stream": False,
                "options": {"num_ctx": cfg.get("num_ctx", 4096), "num_predict": 1}}

    def phase_drain(self):
        n = self.wait_inflight()
        self.record("A drain", "requests were in flight when the drain began", "OBSERVED", f"{n} in flight")
        t0 = time.time()
        self.lsched("drain")
        got, tries, code = None, 0, None
        while time.time() - t0 < self.t["drain_wait"]:
            code = self.daemon.poll()
            if code is not None:
                break
            if got is None:
                tries += 1
                st, hdr, _ = self.http("POST", "/api/chat", self.probe_body(), {"X-Lsched-Class": "service"}, timeout=10)
                if st == 503:
                    got = hdr
            time.sleep(0.2)
        t_exit = time.time()
        if got is not None:
            self.record("A drain", "a new request is refused with 503 and a Retry-After", "PASS" if "Retry-After" in got else "FAIL",
                        f"Retry-After {got.get('Retry-After')}")
        elif code is not None:
            self.record("A drain", "a new request is refused with 503 and a Retry-After", "OBSERVED",
                        f"the daemon was done after {t_exit - t0:.1f} s, before a probe got a 503 ({tries} tried)")
        else:
            self.record("A drain", "a new request is refused with 503 and a Retry-After", "FAIL", f"no 503 in {tries} tries")
        self.record("A drain", "the daemon exits by itself once its work is done",
                    "PASS" if code == 0 else "FAIL", f"exit code {code}, {t_exit - t0:.0f} s after the drain command"
                    if code is not None else f"still running after {self.t['drain_wait']:.0f} s")
        if code is None:
            self.hard_stop()
        _, text = self.lsched("audit", "--last", "40")
        self.record("A drain", "the audit log records DRAINED", "PASS" if "DRAINED" in text else "FAIL")
        window = [r for r in self.rows() if t0 <= r.get("ts", 0) <= t_exit + 5 and r.get("error") and CUT_OFF.search(r["error"])]
        cut = [r for r in window if r.get("ttft") is not None]      # first bytes had arrived, then the stream died
        self.record("A drain", "no answer was cut off mid-stream", "PASS" if not cut else "FAIL",
                    f"{len(cut)} stream(s) died after starting: {cut[0]['error'][:80]}" if cut else
                    (f"{len(window)} connection(s) reset in the last moments, before any answer began (requests arriving as the daemon exited)"
                     if window else ""))
        self.restart_and_resume("A drain", "after the restart agents carry on")

    def phase_kill(self):
        n = self.wait_inflight()
        self.record("B kill -9", "requests were in flight when the daemon was killed", "OBSERVED", f"{n} in flight")
        os.kill(self.daemon.pid, signal.SIGKILL)
        self.daemon.wait(timeout=10)
        self.say("daemon killed with SIGKILL")
        time.sleep(self.a.down_s)
        self.restart_and_resume("B kill -9", "a restart on the same home works and agents carry on")
        ok, text = self.lsched("verify")
        self.record("B kill -9", "the audit chain is intact after the crash", "PASS" if ok == 0 else "FAIL", text.strip()[:100])

    def phase_outage(self):
        stop = self.a.ollama_stop_cmd or "pkill -f 'ollama serve'"
        start = self.a.ollama_start_cmd or f"nohup ollama serve > {shlex.quote(str(self.out / 'ollama-serve.log'))} 2>&1 &"
        self.say(f"stopping Ollama: {stop}")
        subprocess.run(stop, shell=True)
        t0 = time.time()
        gone = self.wait_for(lambda: self._ollama_get("/api/tags")[0] is None, 15)
        if not gone:
            self.record("C outage", "Ollama was stopped", "OBSERVED",
                        "it answered again within seconds (a service manager restarted it), so no outage was made; "
                        "use --ollama-stop-cmd with a command that keeps it down")
            return
        red, first_red = False, None
        probe_status = None
        while time.time() - t0 < self.t["outage_s"]:
            st, h = self.health()
            if st == 503 and first_red is None:
                red, first_red = True, time.time() - t0
            if probe_status is None and time.time() - t0 > 8:
                probe_status = self.http("POST", "/api/chat", self.probe_body(), {"X-Lsched-Class": "service"}, timeout=20)[0]
            time.sleep(2)
        self.record("C outage", "health turned unhealthy", "OBSERVED",
                    f"after {first_red:.0f} s" if red else f"it stayed ok for the whole {self.t['outage_s']:.0f} s")
        self.record("C outage", "a request during the outage got an error, not a hang", "OBSERVED", f"HTTP {probe_status}")
        alive = self.daemon.poll() is None
        self.record("C outage", "the daemon survived the outage", "PASS" if alive else "FAIL")
        self.say(f"starting Ollama: {start}")
        subprocess.run(start, shell=True)
        t1 = time.time()
        up = self.wait_for(lambda: self._ollama_get("/api/tags")[0] == 200, 120)
        if not up:
            self.record("C outage", "Ollama came back", "FAIL", "it did not answer within 120 s; start it by hand")
            return
        healthy = self.wait_for(lambda: self.health()[0] == 200 and self.health()[1].get("ok"), self.t["health_wait"], every=2)
        self.record("C outage", "health is ok again after Ollama is back", "PASS" if healthy else "FAIL",
                    f"{time.time() - t1:.0f} s" if healthy else f"not ok after {self.t['health_wait']} s")
        got = self.wait_for(lambda: self.resumed(t1), self.t["resume_wait"], every=3)
        self.record("C outage", "every agent got an answer again", "PASS" if got else "FAIL",
                    f"{self.ok_since(t1)}")

    def restart_and_resume(self, phase, label):
        ok = self.start_daemon()
        t1 = time.time()
        self.record(phase, "the daemon restarted and reports healthy", "PASS" if ok else "FAIL",
                    "" if ok else "health not ok in time; see daemon.log")
        if not ok:
            return
        got = self.wait_for(lambda: self.resumed(t1), self.t["resume_wait"], every=3)
        self.record(phase, label, "PASS" if got else "FAIL", f"successful calls since restart: {self.ok_since(t1)}")

    def hard_stop(self):
        try:
            os.kill(self.daemon.pid, signal.SIGKILL)
            self.daemon.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass

    # -- run ------------------------------------------------------------------------------------------------------
    def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        if not self.preflight():
            return 2
        self.say(f"drill folder {self.out}; about {self._estimate()} minutes; no input needed")
        try:
            ok = self.start_daemon()
            self.record("setup", "daemon started and healthy", "PASS" if ok else "FAIL", "" if ok else "see daemon.log")
            if not ok:
                return 1
            self.start_agents()
            self.say(f"agents running; warming up for {self.t['warmup']:.0f} s")
            time.sleep(self.t["warmup"])
            ok_now = self.ok_since(0)
            self.record("setup", "agents were getting answers before anything was broken",
                        "PASS" if self.resumed(0) else "FAIL", f"{ok_now}")
            if not self.resumed(0):
                return 1
            self.phase_drain()
            if self.daemon and self.daemon.poll() is None:
                time.sleep(self.a.between_s)
                self.phase_kill()
            if self.a.with_outage and self.daemon and self.daemon.poll() is None:
                time.sleep(self.a.between_s)
                self.phase_outage()
        finally:
            self.finish()
        return 1 if any(r[2] == "FAIL" for r in self.results) else 0

    def _estimate(self):
        t = self.t
        return int((t["warmup"] + t["drain_wait"] / 2 + 3 * (t["health_wait"] / 2 + t["resume_wait"] / 2)
                    + (t["outage_s"] + 120 if self.a.with_outage else 0)) / 60) + 2

    def finish(self):
        if self.agents and self.agents.poll() is None:
            self.agents.send_signal(signal.SIGINT)
            try:
                self.agents.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.agents.kill()
        if self.daemon and self.daemon.poll() is None:
            self.lsched("drain")
            try:
                self.daemon.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.hard_stop()
        code, text = self.lsched("verify")
        self.record("end", "the audit chain is intact", "PASS" if code == 0 else "FAIL", text.strip()[:100])
        _, rep = self.lsched("report", "--since", "2")
        lines = [f"{'verdict':9} {'phase':10} check"]
        for ph, name, v, d in self.results:
            lines.append(f"{v:9} {ph:10} {name}" + (f"  ({d})" if d else ""))
        n = {k: sum(1 for r in self.results if r[2] == k) for k in ("PASS", "FAIL", "OBSERVED")}
        lines.append(f"\n{n['PASS']} passed, {n['FAIL']} failed, {n['OBSERVED']} observed")
        text = "\n".join(lines) + "\n\n" + rep
        (self.out / "drill-report.txt").write_text(text)
        (self.out / "drill-report.json").write_text(json.dumps([dict(zip(("phase", "check", "verdict", "detail"), r)) for r in self.results], indent=1))
        print("\n" + text)
        print(f"saved {self.out}/drill-report.txt (send me this file, agents/summary-style logs are in {self.out}/agents)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="new folder for logs and the report")
    ap.add_argument("--home", default="~/.lsched")
    ap.add_argument("--ollama", default="auto", help="'auto' or http://host:11434 (passed to `lschedaemon run`)")
    ap.add_argument("--proxy-port", type=int, default=11435)
    ap.add_argument("--proxy-hold", type=float, default=90.0)
    ap.add_argument("--tick", type=float, default=1.0)
    ap.add_argument("--docs", default=str(ROOT / "lsched"), help="folder whose .py/.md/.txt files the analyst and reviewer read (default: the lsched package)")
    ap.add_argument("--agents-config", default=str(HERE / "workday.drill.json"))
    ap.add_argument("--with-outage", action="store_true", help="also stop and restart Ollama (phase C)")
    ap.add_argument("--ollama-stop-cmd", help="shell command that stops Ollama (default: pkill -f 'ollama serve')")
    ap.add_argument("--ollama-start-cmd", help="shell command that starts it again (default: nohup ollama serve &)")
    ap.add_argument("--warmup", type=float, default=150.0)
    ap.add_argument("--drain-wait", type=float, default=180.0)
    ap.add_argument("--health-wait", type=float, default=90.0)
    ap.add_argument("--resume-wait", type=float, default=300.0)
    ap.add_argument("--outage-s", type=float, default=60.0)
    ap.add_argument("--between-s", type=float, default=30.0, help="pause between phases")
    ap.add_argument("--down-s", type=float, default=15.0, help="how long the daemon stays dead in phase B")
    return Drill(ap.parse_args(argv)).run()


if __name__ == "__main__":
    sys.exit(main())
