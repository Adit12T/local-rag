"""Shared state for the API routers: config, index, pipeline, auth, and the per-request principal.

Every router gets the same AppContext, so access control, audit logging and the query log work the
same way in every mode (Ask, Support, Search Lab, Data, Research, Code, Eval, Admin).
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

from .access import SYSTEM, AccessPolicy, Principal
from .config import Config


@dataclass
class AppContext:
    cfg: Config
    llm: Any
    indexer: Any
    pipeline: Any
    policy: AccessPolicy
    auth: Any = None            # Auth when access_control is on
    chats: Any = None
    upload_dir: Path | None = None
    extras: dict = field(default_factory=dict)  # mode services (sql, eval, research, code, support)
    log_lock: threading.Lock = field(default_factory=threading.Lock)

    # ---------- who is asking ----------

    @staticmethod
    def principal(request: Request) -> Principal:
        return getattr(request.state, "principal", None) or SYSTEM

    def require_admin(self, request: Request) -> Principal:
        p = self.principal(request)
        if not p.admin:
            self.audit(request, "denied", request.url.path, "denied")
            raise HTTPException(status_code=403, detail="admins only")
        return p

    def owner(self, request: Request) -> str | None:
        """Owner key for per-user records (chats, research jobs); None = single-user mode."""
        return self.principal(request).name if self.cfg.access_control else None

    # ---------- access-aware retrieval filters ----------

    def acl(self, principal: Principal) -> list[str] | None:
        return self.indexer.acl_filter(principal) if self.cfg.access_control else None

    def filters(self, principal: Principal, roots=None, exts=None, files=None) -> dict:
        """Validated retrieval filters + the access pre-filter. Unknown or unreadable values are dropped."""
        allowed_roots = {str(p) for p in self.cfg.paths}
        out = {"roots": [r for r in (roots or []) if r in allowed_roots] or None,
               "exts": [e.lower() for e in (exts or []) if e.lower() in self.cfg.extensions] or None}
        if files:
            known = set(self.indexer.store.paths())
            out["files"] = [f for f in files if f in known and self.indexer.can_read(principal, f)] or None
        acl = self.acl(principal)
        if acl is not None:
            out["acl"] = acl
        return out

    # ---------- audit + query log ----------

    def audit(self, request: Request | None, action: str, resource: str = "", decision: str = "ok", detail=None):
        if self.auth is None:
            return
        user = self.principal(request).name if request is not None else "system"
        if request is not None and request.client:
            detail = {"ip": request.client.host, **(detail or {})} if isinstance(detail, (dict, type(None))) else detail
        self.auth.audit(user, action, resource, decision, detail)

    def log_query(self, entry: dict):
        if not self.cfg.log_queries:
            return
        path = self.cfg.data_dir / "queries.jsonl"
        with self.log_lock:
            if path.exists() and path.stat().st_size > 5_000_000:
                path.replace(path.with_suffix(".jsonl.1"))
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
