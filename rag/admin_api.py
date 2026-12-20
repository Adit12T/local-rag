"""Admin API: users, groups, folder access rules, audit log, and an access checker.

Only available with access_control on; every route requires an admin and is audited.
"""
from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .access import AccessPolicy, Principal
from .context import AppContext


class NewUser(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=10, max_length=256)
    groups: list[str] = Field(default_factory=list, max_length=50)
    admin: bool = False


class UserChange(BaseModel):
    groups: list[str] | None = Field(default=None, max_length=50)
    admin: bool | None = None
    disabled: bool | None = None
    password: str | None = Field(default=None, min_length=10, max_length=256)


class Rule(BaseModel):
    path: str = Field(min_length=1, max_length=1000)
    groups: list[str] = Field(min_length=1, max_length=50)


class Rules(BaseModel):
    rules: list[Rule] = Field(max_length=500)


def install(app: FastAPI, ctx: AppContext):
    auth = ctx.auth
    if auth is None:
        return

    def admin(request: Request) -> Principal:
        return ctx.require_admin(request)

    @app.get("/api/admin/users")
    def users(request: Request):
        admin(request)
        return {"users": auth.users()}

    @app.post("/api/admin/users")
    def add_user(body: NewUser, request: Request):
        admin(request)
        try:
            name = auth.add_user(body.name, body.password, body.groups, body.admin)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        ctx.audit(request, "user.add", name, "ok", {"groups": body.groups, "admin": body.admin})
        return {"user": name}

    @app.patch("/api/admin/users/{name}")
    def change_user(name: str, body: UserChange, request: Request):
        me = admin(request)
        if name == me.name and (body.admin is False or body.disabled):
            raise HTTPException(400, "you cannot remove your own admin rights or disable yourself")
        try:
            auth.update_user(name, body.groups, body.admin, body.disabled, body.password)
        except KeyError:
            raise HTTPException(404, "no such user") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        changed = {k: v for k, v in body.model_dump().items() if v is not None and k != "password"}
        if body.password:
            changed["password"] = "changed"
        ctx.audit(request, "user.change", name, "ok", changed)
        return {"ok": True}

    @app.delete("/api/admin/users/{name}")
    def delete_user(name: str, request: Request):
        me = admin(request)
        if name == me.name:
            raise HTTPException(400, "you cannot delete yourself")
        auth.delete_user(name)
        ctx.audit(request, "user.delete", name)
        return {"ok": True}

    @app.get("/api/admin/rules")
    def rules(request: Request):
        admin(request)
        return {"rules": auth.rules(), "default_groups": ctx.policy.default_groups,
                "paths": [str(p) for p in ctx.cfg.paths]}

    @app.put("/api/admin/rules")
    def set_rules(body: Rules, request: Request):
        admin(request)
        roots = [str(p) for p in ctx.cfg.paths]
        try:
            check = AccessPolicy(True, [r.model_dump() for r in body.rules])
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        outside = [r["path"] for r in check.rules
                   if not any(r["path"] == root or r["path"].startswith(root.rstrip("/") + "/") for root in roots)]
        if outside:
            raise HTTPException(400, "rules must be inside the configured paths: " + ", ".join(outside))
        auth.set_rules(check.rules)
        ctx.policy.set_rules(check.rules)
        ctx.audit(request, "rules.set", "", "ok", {"rules": check.rules})
        # Re-stamp affected files in the background; vectors come from the embedding cache.
        threading.Thread(target=ctx.indexer.relabel, daemon=True, name="rag-relabel").start()
        return {"rules": check.rules, "relabel": "started"}

    @app.get("/api/admin/audit")
    def audit(request: Request, limit: int = 200, user: str | None = None):
        admin(request)
        return {"rows": auth.audit_rows(min(max(limit, 1), 2000), user), "chain": auth.verify_audit()}

    @app.get("/api/admin/check")
    def check(request: Request, user: str, path: str):
        """Can <user> read <path>? Answers from the same policy and labels that retrieval uses."""
        admin(request)
        p = auth.principal(user)
        if p is None:
            raise HTTPException(404, "no such user (or disabled)")
        real = str(Path(path).expanduser().resolve())
        label = ctx.indexer.store.acl_of(real) or ctx.policy.label(real)
        allowed = p.can_read(label)
        ctx.audit(request, "access.check", real, "ok", {"user": user, "allowed": allowed})
        return {"user": user, "path": real, "label": label, "indexed": ctx.indexer.store.acl_of(real) is not None,
                "allowed": allowed, "user_groups": sorted(p.all_groups)}
