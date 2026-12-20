"""Local users, server-side sessions, CSRF tokens, login throttling and a tamper-evident audit log.

- Passwords: Argon2id (argon2-cffi, the OWASP-recommended default). Never stored or logged in clear.
- Sessions: a random 256-bit id in an HttpOnly, SameSite=Strict cookie. Only its SHA-256 is stored,
  so a copy of the database cannot be replayed as a cookie. Idle and absolute timeouts; a new id on
  every login.
- CSRF: each session has a random token that must come back in the X-CSRF-Token header on writes.
- Audit: append-only rows, each with the SHA-256 of the previous row (hash chain), so edits or
  deletions in the middle are detectable with `verify_audit()`.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from .access import Principal, clean_group

_NAME_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789_.-")
MIN_PASSWORD = 10


def clean_user(name: str) -> str:
    n = str(name).strip().lower()
    if not (1 <= len(n) <= 64) or set(n) - _NAME_CHARS or n in ("system", "admin-api"):
        raise ValueError("user names use a-z, 0-9, '_', '.', '-' (1-64 characters)")
    return n


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Throttle:
    """Slows down password guessing: after 5 failures for a user or an address, wait 30 s, doubling."""

    def __init__(self, free: int = 5, base: float = 30.0, cap: float = 900.0):
        self.free, self.base, self.cap = free, base, cap
        self.fail: dict[str, tuple[int, float]] = {}
        self.lock = threading.Lock()

    def wait(self, *keys: str) -> float:
        now = time.time()
        with self.lock:
            return max([0.0] + [until - now for n, until in (self.fail.get(k, (0, 0.0)) for k in keys)])

    def failed(self, *keys: str):
        now = time.time()
        with self.lock:
            for k in keys:
                n = self.fail.get(k, (0, 0.0))[0] + 1
                delay = 0.0 if n < self.free else min(self.cap, self.base * 2 ** (n - self.free))
                self.fail[k] = (n, now + delay)
            if len(self.fail) > 10000:  # bounded memory
                self.fail = dict(list(self.fail.items())[-5000:])

    def ok(self, *keys: str):
        with self.lock:
            for k in keys:
                self.fail.pop(k, None)


class Auth:
    def __init__(self, db_path: Path, session_hours: float = 12, idle_minutes: float = 120):
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.lock = threading.RLock()
        self.ph = PasswordHasher()
        self.session_s, self.idle_s = session_hours * 3600, idle_minutes * 60
        self.throttle = Throttle()  # per address and per user-from-address: 5 free tries
        # per user from anywhere: only a backstop against guessing spread over many addresses, so set high
        # enough that a stranger cannot lock a real user out with a few wrong passwords
        self.user_throttle = Throttle(free=30, base=60.0)
        self._dummy = self.ph.hash(secrets.token_hex(16))  # equal work when the user does not exist
        with self.lock, self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, pw TEXT, groups TEXT,"
                            " admin INTEGER, disabled INTEGER DEFAULT 0, created REAL)")
            self.db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, user TEXT, csrf TEXT,"
                            " created REAL, seen REAL)")
            self.db.execute("CREATE TABLE IF NOT EXISTS audit (n INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL,"
                            " user TEXT, action TEXT, resource TEXT, decision TEXT, detail TEXT, prev TEXT, hash TEXT)")
            self.db.execute("CREATE TABLE IF NOT EXISTS access_rules (path TEXT PRIMARY KEY, groups TEXT)")

    # ---------- users ----------

    def count_users(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def add_user(self, name: str, password: str, groups=(), admin: bool = False) -> str:
        name = clean_user(name)
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"password must have at least {MIN_PASSWORD} characters")
        gs = sorted({clean_group(g) for g in groups})
        with self.lock, self.db:
            if self.db.execute("SELECT 1 FROM users WHERE name=?", (name,)).fetchone():
                raise ValueError(f"user {name} already exists")
            self.db.execute("INSERT INTO users VALUES (?,?,?,?,0,?)",
                            (name, self.ph.hash(password), json.dumps(gs), int(admin), time.time()))
        return name

    def update_user(self, name: str, groups=None, admin: bool | None = None, disabled: bool | None = None,
                    password: str | None = None):
        name = clean_user(name)
        with self.lock, self.db:
            if not self.db.execute("SELECT 1 FROM users WHERE name=?", (name,)).fetchone():
                raise KeyError(name)
            if groups is not None:
                self.db.execute("UPDATE users SET groups=? WHERE name=?",
                                (json.dumps(sorted({clean_group(g) for g in groups})), name))
            if admin is not None:
                self.db.execute("UPDATE users SET admin=? WHERE name=?", (int(admin), name))
            if disabled is not None:
                self.db.execute("UPDATE users SET disabled=? WHERE name=?", (int(disabled), name))
            if password is not None:
                if len(password) < MIN_PASSWORD:
                    raise ValueError(f"password must have at least {MIN_PASSWORD} characters")
                self.db.execute("UPDATE users SET pw=? WHERE name=?", (self.ph.hash(password), name))
            if disabled or password is not None or groups is not None or admin is not None:
                self.db.execute("DELETE FROM sessions WHERE user=?", (name,))  # changes apply at once

    def delete_user(self, name: str):
        name = clean_user(name)
        with self.lock, self.db:
            self.db.execute("DELETE FROM users WHERE name=?", (name,))
            self.db.execute("DELETE FROM sessions WHERE user=?", (name,))

    def users(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT name, groups, admin, disabled, created FROM users ORDER BY name").fetchall()
        return [{"name": r[0], "groups": json.loads(r[1]), "admin": bool(r[2]), "disabled": bool(r[3]),
                 "created": r[4]} for r in rows]

    def principal(self, name: str) -> Principal | None:
        with self.lock:
            row = self.db.execute("SELECT groups, admin, disabled FROM users WHERE name=?", (name,)).fetchone()
        if not row or row[2]:
            return None
        return Principal(name, frozenset(json.loads(row[0])), bool(row[1]))

    def check_password(self, name: str, password: str) -> Principal | None:
        try:
            name = clean_user(name)
        except ValueError:
            name = ""
        with self.lock:
            row = self.db.execute("SELECT pw, disabled FROM users WHERE name=?", (name,)).fetchone() if name else None
        try:
            self.ph.verify(row[0] if row else self._dummy, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return None
        if not row or row[1]:
            return None
        if self.ph.check_needs_rehash(row[0]):
            with self.lock, self.db:
                self.db.execute("UPDATE users SET pw=? WHERE name=?", (self.ph.hash(password), name))
        return self.principal(name)

    # ---------- sessions ----------

    def create_session(self, user: str) -> tuple[str, str]:
        sid, csrf, now = secrets.token_urlsafe(32), secrets.token_urlsafe(24), time.time()
        with self.lock, self.db:
            self.db.execute("DELETE FROM sessions WHERE created < ? OR seen < ?",
                            (now - self.session_s, now - self.idle_s))
            self.db.execute("INSERT INTO sessions VALUES (?,?,?,?,?)", (_sha(sid), user, csrf, now, now))
        return sid, csrf

    def session(self, sid: str | None) -> tuple[Principal, str] | None:
        if not sid or len(sid) > 200:
            return None
        now = time.time()
        with self.lock, self.db:
            row = self.db.execute("SELECT user, csrf, created, seen FROM sessions WHERE id=?", (_sha(sid),)).fetchone()
            if not row:
                return None
            if row[2] < now - self.session_s or row[3] < now - self.idle_s:
                self.db.execute("DELETE FROM sessions WHERE id=?", (_sha(sid),))
                return None
            if now - row[3] > 60:
                self.db.execute("UPDATE sessions SET seen=? WHERE id=?", (now, _sha(sid)))
        p = self.principal(row[0])
        return (p, row[1]) if p else None

    def end_session(self, sid: str | None):
        if sid:
            with self.lock, self.db:
                self.db.execute("DELETE FROM sessions WHERE id=?", (_sha(sid),))

    @staticmethod
    def csrf_ok(expected: str, given: str | None) -> bool:
        return bool(given) and hmac.compare_digest(expected.encode(), given.encode())

    # ---------- access rules (editable in the admin UI; seeded from config.yaml) ----------

    def rules(self) -> list[dict]:
        with self.lock:
            return [{"path": p, "groups": json.loads(g)}
                    for p, g in self.db.execute("SELECT path, groups FROM access_rules ORDER BY path")]

    def set_rules(self, rules: list[dict]):
        with self.lock, self.db:
            self.db.execute("DELETE FROM access_rules")
            self.db.executemany("INSERT INTO access_rules VALUES (?,?)",
                                [(r["path"], json.dumps(r["groups"])) for r in rules])

    def seeded(self) -> bool:
        with self.lock:
            return self.db.execute("SELECT 1 FROM access_rules LIMIT 1").fetchone() is not None

    # ---------- audit ----------

    def audit(self, user: str, action: str, resource: str = "", decision: str = "ok", detail=None):
        with self.lock, self.db:
            prev = (self.db.execute("SELECT hash FROM audit ORDER BY n DESC LIMIT 1").fetchone() or ["0" * 64])[0]
            ts = time.time()
            body = json.dumps([ts, user, action, resource, decision, detail], default=str)[:4000]
            self.db.execute("INSERT INTO audit (ts, user, action, resource, decision, detail, prev, hash)"
                            " VALUES (?,?,?,?,?,?,?,?)",
                            (ts, user, action, resource[:500], decision, body, prev, _sha(prev + body)))

    def audit_rows(self, limit: int = 200, user: str | None = None) -> list[dict]:
        sql, args = "SELECT n, ts, user, action, resource, decision, detail FROM audit", []
        if user:
            sql, args = sql + " WHERE user=?", [user]
        with self.lock:
            rows = self.db.execute(sql + " ORDER BY n DESC LIMIT ?", args + [limit]).fetchall()
        out = []
        for n, ts, u, action, res, dec, body in rows:
            detail = json.loads(body)[5] if body else None
            out.append({"n": n, "ts": ts, "user": u, "action": action, "resource": res, "decision": dec,
                        "detail": detail})
        return out

    def verify_audit(self) -> dict:
        prev, n = "0" * 64, 0
        with self.lock:
            for n, body, p, h in self.db.execute("SELECT n, detail, prev, hash FROM audit ORDER BY n"):
                if p != prev or h != _sha(prev + body):
                    return {"ok": False, "broken_at": n}
                prev = h
        return {"ok": True, "rows": n}
