"""SQLite persistence: job table, decayed per-user usage, and a hash-chained
audit log.

The CLI and the daemon are separate processes that talk only through this
database (plus state.json for the live resource view), so the daemon can be
restarted without losing the queue.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from .spec import PENDING, RUNNING, JobSpec

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  spec TEXT NOT NULL, state TEXT NOT NULL,
  submit_ts REAL, first_start_ts REAL, start_ts REAL, end_ts REAL,
  requeues INTEGER DEFAULT 0, reason TEXT, exit_code INTEGER,
  alloc TEXT, pid INTEGER, cancel_req INTEGER DEFAULT 0,
  progress REAL DEFAULT 0, tokens INTEGER DEFAULT 0, tool_calls INTEGER DEFAULT 0,
  peak_ram_mb REAL DEFAULT 0, peak_vram_mb REAL DEFAULT 0,
  cpu_seconds REAL DEFAULT 0, run_seconds REAL DEFAULT 0, note TEXT
);
CREATE TABLE IF NOT EXISTS usage(user TEXT PRIMARY KEY, value REAL, ts REAL);
CREATE TABLE IF NOT EXISTS audit(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, event TEXT, job_id INTEGER,
  detail TEXT, prev TEXT, hash TEXT
);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""

# Schema versions live in PRAGMA user_version. SCHEMA above always describes the LATEST layout (every statement is
# IF NOT EXISTS, so it also fills in what an older database lacks); MIGRATIONS holds the data changes a plain
# CREATE cannot make, keyed by the version they produce, each a list of SQL statements run in one transaction.
SCHEMA_VERSION = 1
MIGRATIONS: dict = {}


class SchemaError(RuntimeError):
    pass

GENESIS = "0" * 64


@dataclass
class Job:
    id: int
    spec: JobSpec
    state: str
    submit_ts: float
    first_start_ts: Optional[float] = None
    start_ts: Optional[float] = None
    end_ts: Optional[float] = None
    requeues: int = 0
    reason: Optional[str] = None
    exit_code: Optional[int] = None
    alloc: Optional[str] = None
    pid: Optional[int] = None
    cancel_req: int = 0
    progress: float = 0.0
    tokens: int = 0
    tool_calls: int = 0
    peak_ram_mb: float = 0.0
    peak_vram_mb: float = 0.0
    cpu_seconds: float = 0.0
    run_seconds: float = 0.0
    note: Optional[str] = None
    prog0: float = 0.0          # progress when the current attempt started (not persisted; used for ETAs)
    prog_hist: list = field(default_factory=list)   # [(ts, progress)] each time progress rose this attempt (not persisted)


class Store:
    def __init__(self, path):
        self.conn = sqlite3.connect(str(path), timeout=15, isolation_level=None,
                                    check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._audit_lock = threading.RLock()      # audit rows chain on the previous hash: one writer at a time
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        v = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if v > SCHEMA_VERSION:
            raise SchemaError(f"this database is schema version {v}, newer than this lsched understands "
                              f"({SCHEMA_VERSION}); upgrade lsched, or use a different --home")
        for target in range(v + 1, SCHEMA_VERSION + 1):
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in MIGRATIONS.get(target, []):
                    self.conn.execute(stmt)
                self.conn.execute(f"PRAGMA user_version = {target}")
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise

    # -- small key/value state (operator controls, audit anchor) ---------------------
    def get_meta(self, key: str, default=None):
        r = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def set_meta(self, key: str, value) -> None:
        with self._audit_lock:
            if value is None:
                self.conn.execute("DELETE FROM meta WHERE key=?", (key,))
            else:
                self.conn.execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                                  (key, str(value)))

    # -- jobs --------------------------------------------------------------
    @staticmethod
    def _job(row) -> Job:
        d = dict(row)
        d["spec"] = JobSpec.from_json(d["spec"])
        return Job(**d)

    def submit(self, spec: JobSpec, now: Optional[float] = None) -> int:
        now = time.time() if now is None else now
        cur = self.conn.execute(
            "INSERT INTO jobs(spec,state,submit_ts) VALUES(?,?,?)",
            (spec.to_json(), PENDING, now))
        jid = cur.lastrowid
        self.audit("SUBMIT", jid, {"name": spec.name, "user": spec.user,
                                   "class": spec.cls, "cpus": spec.cpus,
                                   "ram_mb": spec.ram_mb, "vram_mb": spec.vram_mb,
                                   "model": spec.model, "egress": spec.egress}, now)
        return jid

    def get(self, jid: int) -> Optional[Job]:
        r = self.conn.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        return self._job(r) if r else None

    def list(self, states=None) -> list:
        if states:
            q = ",".join("?" * len(states))
            rows = self.conn.execute(
                f"SELECT * FROM jobs WHERE state IN ({q}) ORDER BY id", list(states))
        else:
            rows = self.conn.execute("SELECT * FROM jobs ORDER BY id")
        return [self._job(r) for r in rows.fetchall()]

    def update(self, jid: int, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self.conn.execute(f"UPDATE jobs SET {cols} WHERE id=?",
                          list(fields.values()) + [jid])

    def request_cancel(self, jid: int) -> bool:
        cur = self.conn.execute(
            "UPDATE jobs SET cancel_req=1 WHERE id=? AND state IN (?,?)",
            (jid, PENDING, RUNNING))
        return cur.rowcount > 0

    # -- usage (exponentially decayed, for fair-share) ----------------------
    def add_usage(self, user: str, cost: float, now: float, halflife: float) -> None:
        r = self.conn.execute("SELECT value, ts FROM usage WHERE user=?", (user,)).fetchone()
        val = cost
        if r:
            val += r["value"] * 0.5 ** (max(0.0, now - r["ts"]) / halflife)
        self.conn.execute(
            "INSERT INTO usage(user,value,ts) VALUES(?,?,?) "
            "ON CONFLICT(user) DO UPDATE SET value=excluded.value, ts=excluded.ts",
            (user, val, now))

    def usage(self, now: float, halflife: float) -> dict:
        out = {}
        for r in self.conn.execute("SELECT user, value, ts FROM usage"):
            out[r["user"]] = r["value"] * 0.5 ** (max(0.0, now - r["ts"]) / halflife)
        return out

    # -- audit log ---------------------------------------------------------
    @staticmethod
    def _hash(prev, ts, event, job_id, detail) -> str:
        blob = f"{prev}|{ts!r}|{event}|{job_id}|{detail}".encode()
        return hashlib.sha256(blob).hexdigest()

    def audit(self, event: str, job_id: Optional[int], detail: dict,
              ts: Optional[float] = None) -> None:
        ts = time.time() if ts is None else ts
        detail_s = json.dumps(detail, sort_keys=True, default=str)
        with self._audit_lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                r = self.conn.execute(
                    "SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
                prev = r["hash"] if r else self.get_meta("audit_anchor", GENESIS)
                h = self._hash(prev, ts, event, job_id, detail_s)
                self.conn.execute(
                    "INSERT INTO audit(ts,event,job_id,detail,prev,hash) VALUES(?,?,?,?,?,?)",
                    (ts, event, job_id, detail_s, prev, h))
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise

    def audit_rows(self) -> list:
        return [dict(r) for r in self.conn.execute("SELECT * FROM audit ORDER BY id")]

    def verify_audit(self, last: Optional[int] = None):
        """Return (ok, first_bad_id). Detects edited, deleted or reordered rows.

        After a prune the chain starts at the anchor the prune stored, so what remains still verifies. With
        `last`, only the newest `last` rows are checked, each against its own stored predecessor (cheap, for
        routine checks on a big log); the full check is the default.
        """
        if last:
            rows = list(self.conn.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (last,)))[::-1]
            prev = rows[0]["prev"] if rows else None
        else:
            rows = self.conn.execute("SELECT * FROM audit ORDER BY id")
            prev = self.get_meta("audit_anchor", GENESIS)
        for r in rows:
            if r["prev"] != prev or r["hash"] != self._hash(
                    prev, r["ts"], r["event"], r["job_id"], r["detail"]):
                return False, r["id"]
            prev = r["hash"]
        return True, None

    def prune_audit(self, before_ts: float, archive_dir=None, keep_last: int = 1000) -> int:
        """Delete audit rows older than `before_ts`, keeping the newest `keep_last`; returns how many went.

        The chain stays verifiable: the hash of the last deleted row is stored as the anchor the surviving rows
        chain to. With `archive_dir` the deleted rows are first written there (gzipped JSON lines), so nothing
        that mattered for an investigation is lost, only moved out of the live database.
        """
        with self._audit_lock:
            cut = self.conn.execute("SELECT id FROM audit ORDER BY id DESC LIMIT 1 OFFSET ?", (keep_last,)).fetchone()
            if cut is None:
                return 0
            rows = list(self.conn.execute("SELECT * FROM audit WHERE ts < ? AND id <= ? ORDER BY id",
                                          (before_ts, cut["id"])))
            if not rows:
                return 0
            if archive_dir is not None:
                import gzip
                d = Path(archive_dir)
                d.mkdir(parents=True, exist_ok=True)
                name = f"audit-{rows[0]['id']}-{rows[-1]['id']}.jsonl.gz"
                tmp = d / (name + ".tmp")
                with gzip.open(tmp, "wt", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(dict(r), sort_keys=True) + "\n")
                tmp.replace(d / name)
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                self.conn.execute("DELETE FROM audit WHERE id <= ?", (rows[-1]["id"],))
                self.conn.execute("INSERT INTO meta(key,value) VALUES('audit_anchor',?) "
                                  "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (rows[-1]["hash"],))
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
            try:
                self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
            return len(rows)
