"""v17.7 operations: audit pruning, schema versions, pause/drain/tune, health, alerts."""
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from lsched import store as store_mod  # noqa: E402
from lsched.store import SchemaError, Store  # noqa: E402
from test_proxy import ProxyBase  # noqa: E402


class AuditPruneTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.st = Store(self.dir / "x.db")
        self.t0 = time.time() - 100000
        for i in range(60):
            self.st.audit("E", None, {"i": i}, self.t0 + i)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pruning_archives_the_old_rows_and_the_rest_still_verifies(self):
        n = self.st.prune_audit(self.t0 + 40, self.dir / "arch", keep_last=5)
        self.assertEqual(n, 40)
        left = self.st.conn.execute("SELECT COUNT(*) FROM audit").fetchone()[0]
        self.assertEqual(left, 20)
        self.assertEqual(self.st.verify_audit(), (True, None))
        arch = list((self.dir / "arch").glob("*.jsonl.gz"))
        self.assertEqual(len(arch), 1)
        import gzip
        self.assertEqual(len(gzip.open(arch[0], "rt").read().splitlines()), 40)
        self.st.audit("E", None, {"after": 1})                         # new rows chain on
        self.assertEqual(self.st.verify_audit(), (True, None))

    def test_tampering_after_a_prune_is_still_detected(self):
        self.st.prune_audit(self.t0 + 40, None, keep_last=5)
        self.st.conn.execute("UPDATE audit SET detail='{\"i\": 999}' WHERE id=50")
        ok, bad = self.st.verify_audit()
        self.assertFalse(ok)
        self.assertEqual(bad, 50)

    def test_the_newest_rows_are_never_pruned(self):
        n = self.st.prune_audit(time.time() + 10, None, keep_last=10)        # everything is "old"
        self.assertEqual(self.st.conn.execute("SELECT COUNT(*) FROM audit").fetchone()[0], 60 - n)
        self.assertGreaterEqual(60 - n, 10)
        self.assertEqual(self.st.verify_audit(), (True, None))

    def test_the_cheap_check_looks_only_at_the_newest_rows(self):
        self.assertEqual(self.st.verify_audit(last=10), (True, None))
        self.st.conn.execute("UPDATE audit SET detail='x' WHERE id=3")
        self.assertEqual(self.st.verify_audit(last=10), (True, None))       # old damage: outside the window
        self.assertFalse(self.st.verify_audit()[0])                         # the full check finds it


class SchemaTests(unittest.TestCase):
    def test_a_new_database_is_stamped_and_a_newer_one_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            st = Store(Path(d) / "a.db")
            self.assertEqual(st.conn.execute("PRAGMA user_version").fetchone()[0], store_mod.SCHEMA_VERSION)
            st.conn.execute(f"PRAGMA user_version = {store_mod.SCHEMA_VERSION + 5}")
            st.conn.close()
            with self.assertRaises(SchemaError):
                Store(Path(d) / "a.db")

    def test_a_migration_runs_once_and_in_order(self):
        with tempfile.TemporaryDirectory() as d:
            Store(Path(d) / "a.db").conn.close()
            old_v, old_m = store_mod.SCHEMA_VERSION, dict(store_mod.MIGRATIONS)
            try:
                store_mod.SCHEMA_VERSION = old_v + 2
                store_mod.MIGRATIONS[old_v + 1] = ["CREATE TABLE step1(a)"]
                store_mod.MIGRATIONS[old_v + 2] = ["CREATE TABLE step2(a)", "INSERT INTO step2 VALUES (1)"]
                st = Store(Path(d) / "a.db")
                self.assertEqual(st.conn.execute("PRAGMA user_version").fetchone()[0], old_v + 2)
                self.assertEqual(st.conn.execute("SELECT a FROM step2").fetchone()[0], 1)
                st.conn.close()
                Store(Path(d) / "a.db")                                       # a second open runs nothing
            finally:
                store_mod.SCHEMA_VERSION = old_v
                store_mod.MIGRATIONS.clear()
                store_mod.MIGRATIONS.update(old_m)

    def test_a_failed_migration_leaves_the_version_alone(self):
        with tempfile.TemporaryDirectory() as d:
            Store(Path(d) / "a.db").conn.close()
            old_v, old_m = store_mod.SCHEMA_VERSION, dict(store_mod.MIGRATIONS)
            try:
                store_mod.SCHEMA_VERSION = old_v + 1
                store_mod.MIGRATIONS[old_v + 1] = ["CREATE TABLE ok1(a)", "THIS IS NOT SQL"]
                with self.assertRaises(Exception):
                    Store(Path(d) / "a.db")
            finally:
                store_mod.SCHEMA_VERSION = old_v
                store_mod.MIGRATIONS.clear()
                store_mod.MIGRATIONS.update(old_m)
            st = Store(Path(d) / "a.db")
            self.assertEqual(st.conn.execute("PRAGMA user_version").fetchone()[0], old_v)
            self.assertIsNone(st.conn.execute("SELECT name FROM sqlite_master WHERE name='ok1'").fetchone())


class OperatorTests(ProxyBase):
    def audit_events(self, name):
        return [json.loads(r["detail"]) for r in self.d.store.audit_rows() if r["event"] == name]

    def test_pause_holds_new_requests_and_resume_releases_them(self):
        self.d.store.set_meta("control", "pause")
        self.d.tick()
        self.assertTrue(self.d.paused)
        self.spawn("a", "tiny:1b", "service", n=2)
        time.sleep(0.6)
        self.assertNotIn("a", self.results)                                  # held: nothing is admitted
        self.d.store.set_meta("control", None)
        self.d.tick()
        self.join(10)
        self.assertEqual(self.results["a"]["status"], 200)
        self.assertEqual([e["mode"] for e in self.audit_events("CONTROL")], ["pause", "run"])

    def test_drain_refuses_new_requests_and_stops_the_daemon_when_idle(self):
        self.d.store.set_meta("control", "drain")
        self.d.tick()
        r = self.post("tiny:1b", "service", n=2)
        self.assertEqual(r["status"], 503)
        self.assertTrue(self.d.stop)                                          # nothing in flight: it is done
        self.assertEqual(len(self.audit_events("DRAINED")), 1)

    def test_a_drained_daemon_does_not_make_the_next_one_drain_too(self):
        self.d.store.set_meta("control", "drain")
        self.d.tick()
        self.assertTrue(self.d.stop)
        self.assertIsNone(self.d.store.get_meta("control"))                   # cleared when the drain finished
        self.d.store.set_meta("control", "drain")                             # e.g. the daemon was killed mid-drain
        d2 = type(self.d)(self.home, self.d.cfg, adapter=self.d.adapter)       # a restart on the same home
        try:
            self.assertIsNone(d2.store.get_meta("control"))
            self.assertFalse(d2.paused)
            self.assertTrue([r for r in d2.store.audit_rows() if "stale drain" in r["detail"]])
        finally:
            d2.store.conn.close()

    def test_drain_waits_for_a_request_in_flight(self):
        self.spawn("a", "mid:7b", "background", n=20)                         # about 1 s
        time.sleep(0.3)
        self.d.store.set_meta("control", "drain")
        self.d.tick()
        self.assertFalse(self.d.stop)
        self.join(10)
        self.d.tick()
        self.assertEqual(self.results["a"]["status"], 200)                    # it was not cut off
        self.assertTrue(self.d.stop)

    def test_tune_changes_the_running_proxys_settings(self):
        self.d.store.set_meta("tune", json.dumps({"hold_s": 77.0, "max_wait_s": 33.0}))
        self.d.tick()
        self.assertEqual(self.gate.hold_s, 77.0)
        self.assertEqual(self.gate.max_wait_s, 33.0)
        self.assertEqual(len(self.audit_events("TUNE")), 1)
        self.d.tick()
        self.assertEqual(len(self.audit_events("TUNE")), 1)                   # applied once, not every tick

    def test_saved_settings_are_announced_once_and_audited_as_restored(self):
        import contextlib
        import io
        self.d.store.set_meta("tune", json.dumps({"protect_interactive": True}))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.d.tick()
            self.d.store.set_meta("tune", json.dumps({"protect_interactive": False}))
            self.d.tick()
        self.assertEqual(buf.getvalue().count("restored operator settings"), 1)       # only the first application is "restored"
        rows = self.audit_events("TUNE")
        self.assertEqual([bool(r.get("restored")) for r in rows], [True, False])
        self.assertTrue(self.gate.protect_interactive is False)

    def test_tune_reset_clears_the_saved_settings(self):
        from lsched import cli
        import argparse
        self.d.store.set_meta("tune", json.dumps({"hold_s": 9.0}))
        ns = argparse.Namespace(home=str(self.home), proxy_hold=None, proxy_max_wait=None, proxy_max_queue=None,
                                proxy_protect_interactive=None, reset=True)
        cli.cmd_tune(ns)
        self.assertIsNone(self.d.store.get_meta("tune"))

    def test_health_is_ok_and_turns_unhealthy_when_the_tick_loop_stops(self):
        self.d.tick()
        st, body = self.get("/lsched/health")
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.d._last_tick_ts = time.time() - 120
        st, body = self.get("/lsched/health")
        self.assertEqual(st, 503)
        self.assertTrue(json.loads(body)["stale"])


class DrainQueuedRequestsTests(ProxyBase):
    """Drill smalldrill1: a request already queued when the drain began was never admitted (dispatch is paused) and the
    daemon waited for it for ever."""

    def _queue_one_while_paused(self):
        self.d.mode, self.d.paused = "pause", True
        out = {}

        def go():
            conn = http.client.HTTPConnection("127.0.0.1", self.px.port, timeout=30)
            conn.request("POST", "/api/generate", json.dumps({"model": "tiny:1b", "prompt": "x", "stream": False,
                                                              "options": {"num_predict": 2}}), {"X-Lsched-Class": "service"})
            r = conn.getresponse()
            out["status"], out["retry"], out["body"] = r.status, r.getheader("Retry-After"), r.read().decode()
            conn.close()
        t = threading.Thread(target=go, daemon=True)
        t.start()
        end = time.time() + 5
        while not self.gate.waiting and time.time() < end:
            time.sleep(0.05)
        self.assertEqual(len(self.gate.waiting), 1)
        return t, out

    def test_a_queued_request_is_refused_when_the_drain_begins(self):
        t, out = self._queue_one_while_paused()
        self.d.mode = "drain"
        t.join(10)
        self.assertEqual(out.get("status"), 503, out)
        self.assertEqual(out["retry"], "30")
        self.assertIn("draining", out["body"])
        self.assertEqual(self.gate.waiting, [])

    def test_pause_alone_keeps_the_queued_request_and_resume_serves_it(self):
        t, out = self._queue_one_while_paused()
        time.sleep(0.6)
        self.assertEqual(len(self.gate.waiting), 1)               # still queued, not refused
        self.d.mode, self.d.paused = "", False
        t.join(20)
        self.assertEqual(out.get("status"), 200, out)


class OutageHealthTests(ProxyBase):
    def test_a_refused_proxied_request_turns_health_unhealthy_until_the_server_answers_again(self):
        self.d.tick()
        self.assertTrue(self.d.health()["ok"])
        self.srv.shutdown()                                       # the model server goes away (and refuses connections)
        self.srv.server_close()
        conn = http.client.HTTPConnection("127.0.0.1", self.px.port, timeout=10)
        conn.request("POST", "/api/generate", json.dumps({"model": "tiny:1b", "prompt": "x", "stream": False}),
                     {"X-Lsched-Class": "service"})
        r = conn.getresponse()
        r.read()
        self.assertEqual(r.status, 502)
        self.assertFalse(self.d.health()["ok"])
        self.d._ps_ok_ts = time.time() + 1                        # a later successful poll clears it
        self.assertTrue(self.d.health()["ok"])


class ProxyClientCompatTests(ProxyBase):
    def test_head_root_is_forwarded_as_the_ollama_command_needs_it(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.px.port, timeout=10)
        conn.request("HEAD", "/")
        r = conn.getresponse()
        self.assertEqual(r.status, 200)
        self.assertEqual(r.read(), b"")
        self.assertEqual(r.getheader("Content-Length"), "17")

    def test_server_and_date_headers_are_not_sent_twice(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.px.port, timeout=10)
        conn.request("GET", "/api/tags")
        r = conn.getresponse()
        r.read()
        names = [k.lower() for k, _ in r.getheaders()]
        self.assertEqual(names.count("server"), 1)
        self.assertEqual(names.count("date"), 1)


class AlertTests(ProxyBase):
    def test_an_alert_runs_the_command_once_per_period_and_is_audited(self):
        out = Path(self.home) / "alert.txt"
        self.d.cfg.alert_cmd = f"{sys.executable} -c \"import os;open(r'{out}','a').write(os.environ['LSCHED_ALERT_KIND']+os.environ['LSCHED_ALERT_JSON']+chr(10))\""
        self.d.cfg.alert_wait_s = 5.0
        self.d.note_wait("interactive", "big:14b", 2.0)                       # below the threshold: nothing
        self.d.note_wait("interactive", "big:14b", 9.0)
        self.d.note_wait("interactive", "big:14b", 9.5)                       # same kind within the period: no second run
        for _ in range(50):
            if out.exists():
                break
            time.sleep(0.1)
        lines = out.read_text().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("slow_request{"))
        rows = [json.loads(r["detail"]) for r in self.d.store.audit_rows() if r["event"] == "ALERT"]
        self.assertEqual([r["kind"] for r in rows], ["slow_request"])

    def test_a_missing_alert_command_does_not_break_anything(self):
        self.d.cfg.alert_cmd = "/nonexistent/hook"
        self.d.alert("server_unreachable", {"x": 1})
        self.assertTrue([r for r in self.d.store.audit_rows() if r["event"] == "ADAPTER_ERROR"])

    def test_maintenance_prunes_old_audit_rows_and_alerts_on_a_broken_chain(self):
        old = time.time() - 40 * 86400
        for i in range(1200):
            self.d.store.audit("OLD", None, {"i": i}, old + i)
        self.d.cfg.audit_retention_days = 30
        self.d._maint_at = 0
        self.d._maintain(time.time())
        n_old = self.d.store.conn.execute("SELECT COUNT(*) FROM audit WHERE event='OLD'").fetchone()[0]
        self.assertLess(n_old, 1200)
        self.assertTrue([r for r in self.d.store.audit_rows() if r["event"] == "AUDIT_PRUNED"])
        self.assertTrue(list((self.home / "audit-archive").glob("*.jsonl.gz")))
        self.d.store.conn.execute("UPDATE audit SET detail='{}' WHERE id=(SELECT MAX(id)-1 FROM audit)")
        self.d._maint_at = 0
        self.d._maintain(time.time())
        self.assertTrue([r for r in self.d.store.audit_rows() if r["event"] == "ALERT"])


class VersionTests(unittest.TestCase):
    def test_the_package_version_matches_the_newest_changelog_entry(self):
        import re
        from pathlib import Path
        import lsched
        text = (Path(__file__).resolve().parent.parent / "CHANGELOG.md").read_text()
        newest = re.search(r"^## (\d+(?:\.\d+)+)", text, re.M).group(1)
        self.assertRegex(lsched.__version__, r"^\d+(\.\d+)+$")
        self.assertEqual(lsched.__version__, newest)


if __name__ == "__main__":
    unittest.main()
