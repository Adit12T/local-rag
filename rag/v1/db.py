"""One SQLite file for the API's own state: keys, usage, jobs, collections, webhooks, idempotency."""
from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

SCHEMA = [
    # version 1
    """
    CREATE TABLE keys (id TEXT PRIMARY KEY, hash TEXT NOT NULL, name TEXT, owner TEXT NOT NULL, scopes TEXT NOT NULL,
        groups TEXT, limits TEXT, created REAL, expires REAL, last_used REAL, revoked REAL);
    CREATE TABLE usage (id TEXT PRIMARY KEY, ts REAL, key_id TEXT, owner TEXT, route TEXT, status INTEGER, ms INTEGER,
        input INTEGER DEFAULT 0, output INTEGER DEFAULT 0, cached INTEGER DEFAULT 0);
    CREATE INDEX usage_key ON usage (key_id, ts);
    CREATE INDEX usage_ts ON usage (ts);
    CREATE TABLE idempotency (key_id TEXT, idem TEXT, fingerprint TEXT, status INTEGER, body TEXT, created REAL,
        PRIMARY KEY (key_id, idem));
    CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT, owner TEXT, groups TEXT, created REAL);
    CREATE TABLE jobs (id TEXT PRIMARY KEY, kind TEXT, key_id TEXT, owner TEXT, collection TEXT, status TEXT,
        payload TEXT, result TEXT, error TEXT, attempts INTEGER DEFAULT 0, next_at REAL DEFAULT 0,
        created REAL, started REAL, finished REAL);
    CREATE INDEX jobs_status ON jobs (status, next_at);
    CREATE TABLE webhooks (id TEXT PRIMARY KEY, owner TEXT, url TEXT, events TEXT, secret TEXT, created REAL,
        disabled INTEGER DEFAULT 0, failures INTEGER DEFAULT 0);
    CREATE TABLE deliveries (id TEXT PRIMARY KEY, webhook TEXT, body TEXT, attempts INTEGER DEFAULT 0, next_at REAL,
        status TEXT DEFAULT 'pending', last TEXT, created REAL);
    """,
]


class Db:
    def __init__(self, path: Path):
        self.conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        try:
            os.chmod(path, 0o600)  # webhook signing secrets live here
        except OSError:
            pass
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA busy_timeout=5000")
            version = self.conn.execute("PRAGMA user_version").fetchone()[0]
            if version > len(SCHEMA):
                raise SystemExit(f"{path} was written by a newer version of local-rag")
            for n, script in enumerate(SCHEMA[version:], version + 1):
                self.conn.executescript(f"BEGIN; {script} PRAGMA user_version={n}; COMMIT;")

    def all(self, sql: str, *args) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def one(self, sql: str, *args) -> dict | None:
        with self.lock:
            r = self.conn.execute(sql, args).fetchone()
            return dict(r) if r else None

    def run(self, sql: str, *args) -> int:
        with self.lock:
            return self.conn.execute(sql, args).rowcount
