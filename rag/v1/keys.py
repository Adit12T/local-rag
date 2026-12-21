"""API keys: `lrag_<id>_<secret>_<checksum>`.

- The secret is 256 random bits, so it is stored as a plain SHA-256: a slow password hash protects
  guessable passwords, and here it would only add CPU work to every request.
- The checksum rejects typos (and lets secret scanners confirm a match) without a database lookup.
- A key never has more access than its owner has *now*: groups are intersected on every request, and
  disabling or deleting the user stops the key at once.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import string
import time
import zlib
from dataclasses import dataclass, field

from ..access import SYSTEM, Principal, clean_group
from .db import Db

SCOPES = {
    "query": "ask questions (/v1/query, chat completions), send feedback",
    "search": "search without the language model",
    "documents:read": "list collections and documents",
    "documents:write": "create collections, add and delete documents",
    "research": "run research jobs",
    "embeddings": "create embeddings",
    "webhooks": "manage webhooks",
    "metrics": "read /metrics",
    "admin": "manage keys, see all usage, and read everything",
}
ADMIN_ONLY = {"admin", "metrics"}
DEFAULT_SCOPES = ["query", "search", "documents:read"]
MAX_DAYS = 365
_ALPHABET = string.ascii_letters + string.digits
_FORMAT = re.compile(r"^lrag_([0-9a-f]{12})_([A-Za-z0-9]{43})_([0-9a-f]{8})$")


def _crc(body: str) -> str:
    return f"{zlib.crc32(body.encode()):08x}"


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@dataclass
class ApiKey:
    id: str
    name: str
    owner: str
    scopes: frozenset
    principal: Principal
    full: bool                      # sees exactly what its owner sees
    limits: dict = field(default_factory=dict)


class Keys:
    def __init__(self, db: Db, auth=None, audit=None):
        self.db, self.auth = db, auth
        self.audit = audit or (lambda *a, **k: None)

    # ---------- use ----------

    def authenticate(self, token: str) -> ApiKey | None:
        m = _FORMAT.match(token or "")
        if not m or not hmac.compare_digest(_crc(token.rpartition("_")[0]), m.group(3)):
            return None
        row = self.db.one("SELECT * FROM keys WHERE id=?", m.group(1))
        if not row or not hmac.compare_digest(row["hash"], _hash(token)):
            return None
        now = time.time()
        if (row["revoked"] and row["revoked"] <= now) or (row["expires"] and row["expires"] <= now):
            return None
        key = self._effective(row)
        if key and now - (row["last_used"] or 0) > 60:
            self.db.run("UPDATE keys SET last_used=? WHERE id=?", now, key.id)
        return key

    def _effective(self, row: dict) -> ApiKey | None:
        scopes, groups = set(json.loads(row["scopes"])), json.loads(row["groups"]) if row["groups"] else None
        limits = json.loads(row["limits"] or "{}")
        if self.auth is None:  # access control is off: one user, everything readable
            if groups is not None:
                return None  # was limited to groups that no longer mean anything: fail closed
            return ApiKey(row["id"], row["name"], row["owner"], frozenset(scopes), SYSTEM, True, limits)
        owner = self.auth.principal(row["owner"])
        if owner is None:
            return None
        if not owner.admin:
            scopes -= ADMIN_ONLY
        if groups is None:
            p = Principal(owner.name, owner.groups, owner.admin and "admin" in scopes)
        else:
            allowed = frozenset(groups) if owner.admin else frozenset(groups) & owner.groups
            p = Principal(owner.name, allowed, False, private=False)
        return ApiKey(row["id"], row["name"], owner.name, frozenset(scopes), p, p == owner, limits)

    # ---------- manage ----------

    def create(self, name: str, owner: str, scopes: list[str], groups: list[str] | None = None, days: int | None = 90,
               limits: dict | None = None, by: str = "cli") -> dict:
        """Returns the key's record plus the secret `key`, which is shown once and never stored."""
        scopes = sorted(set(scopes or DEFAULT_SCOPES))
        if set(scopes) - set(SCOPES):
            raise ValueError(f"unknown scope(s): {', '.join(sorted(set(scopes) - set(SCOPES)))}")
        if self.auth is None:
            owner = SYSTEM.name
            if groups is not None:
                raise ValueError("limiting a key to groups needs access_control: true")
            is_admin = True
        else:
            person = self.auth.principal(owner)
            if person is None:
                raise ValueError(f"no active user {owner!r}")
            is_admin = person.admin
            if groups is not None:
                groups = sorted({clean_group(g) for g in groups})
                if not is_admin and set(groups) - person.groups:
                    raise ValueError("a key can only have groups its owner has")
            if set(scopes) & ADMIN_ONLY and not is_admin:
                raise ValueError("only an admin's key can have the scopes: " + ", ".join(sorted(ADMIN_ONLY)))
            if groups is not None and "admin" in scopes:
                raise ValueError("a key with the admin scope cannot be limited to groups")
        if not days and not is_admin:
            raise ValueError("only an admin can create a key that never expires")
        if days and not 1 <= days <= MAX_DAYS:
            raise ValueError(f"expiry must be 1 to {MAX_DAYS} days")
        limits = {k: int(v) for k, v in (limits or {}).items() if v is not None}
        kid, now = secrets.token_hex(6), time.time()
        body = f"lrag_{kid}_" + "".join(secrets.choice(_ALPHABET) for _ in range(43))
        token = f"{body}_{_crc(body)}"
        self.db.run("INSERT INTO keys (id, hash, name, owner, scopes, groups, limits, created, expires)"
                    " VALUES (?,?,?,?,?,?,?,?,?)", kid, _hash(token), name[:80], owner, json.dumps(scopes),
                    None if groups is None else json.dumps(groups), json.dumps(limits), now,
                    now + days * 86400 if days else None)
        self.audit(by, "key.create", kid, "ok", {"owner": owner, "scopes": scopes, "groups": groups, "days": days})
        return {**self.get(kid), "key": token}

    def rotate(self, kid: str, overlap_hours: float = 24, by: str = "cli") -> dict:
        """A new secret with the same settings; the old key keeps working for the overlap."""
        row = self.db.one("SELECT * FROM keys WHERE id=? AND revoked IS NULL", kid)
        if not row:
            raise KeyError(kid)
        days = max(1, round((row["expires"] - row["created"]) / 86400)) if row["expires"] else None
        new = self.create(row["name"], row["owner"], json.loads(row["scopes"]),
                          json.loads(row["groups"]) if row["groups"] else None, days, json.loads(row["limits"] or "{}"), by)
        self.db.run("UPDATE keys SET revoked=? WHERE id=?", time.time() + max(0, overlap_hours) * 3600, kid)
        self.audit(by, "key.rotate", kid, "ok", {"new": new["id"], "overlap_hours": overlap_hours})
        return new

    def revoke(self, kid: str, by: str = "cli") -> bool:
        done = self.db.run("UPDATE keys SET revoked=? WHERE id=? AND (revoked IS NULL OR revoked>?)",
                           time.time(), kid, time.time())
        if done:
            self.audit(by, "key.revoke", kid)
        return bool(done)

    def get(self, kid: str) -> dict | None:
        rows = self.list(None, kid)
        return rows[0] if rows else None

    def list(self, owner: str | None = None, kid: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM keys WHERE 1=1", []
        if owner is not None:
            sql, args = sql + " AND owner=?", args + [owner]
        if kid is not None:
            sql, args = sql + " AND id=?", args + [kid]
        now, out = time.time(), []
        for r in self.db.all(sql + " ORDER BY created DESC, id", *args):
            status = ("revoked" if r["revoked"] and r["revoked"] <= now else "expired" if r["expires"] and
                      r["expires"] <= now else "rotating" if r["revoked"] else "active")
            out.append({"id": r["id"], "prefix": f"lrag_{r['id']}_…", "name": r["name"], "owner": r["owner"],
                        "scopes": json.loads(r["scopes"]), "groups": json.loads(r["groups"]) if r["groups"] else None,
                        "limits": json.loads(r["limits"] or "{}"), "created": r["created"], "expires": r["expires"],
                        "last_used": r["last_used"], "status": status})
        return out
