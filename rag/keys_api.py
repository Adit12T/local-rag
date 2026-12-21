"""API tab: people manage their own API keys and see their usage; admins see everyone's."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request

from .context import AppContext
from .v1.app import create_key, usage_rows
from .v1.keys import ADMIN_ONLY, SCOPES
from .v1.models import KeyBody
from .v1.problems import ApiError


def install(app: FastAPI, ctx: AppContext):
    api = ctx.extras["api"]
    ctx.extras["modes"].add("api")

    def own(request: Request, kid: str) -> str:
        p, k = ctx.principal(request), api.keys.get(kid)
        if k is None or (k["owner"] != p.name and not p.admin):
            raise HTTPException(404, "no such key")
        return p.name

    @app.get("/api/keys")
    def keys(request: Request):
        p = ctx.principal(request)
        who = None if p.admin else p.name
        scopes = {k: v for k, v in SCOPES.items() if p.admin or k not in ADMIN_ONLY}
        return {"keys": api.keys.list(who), "scopes": scopes, "groups": sorted(p.groups), "admin": p.admin,
                "usage": usage_rows(api, 30, None, who)}

    @app.post("/api/keys")
    def new(body: KeyBody, request: Request):
        p = ctx.principal(request)
        if body.owner and body.owner != p.name and not p.admin:
            raise HTTPException(403, "you can only create keys for yourself")
        try:
            return create_key(api, body, body.owner or p.name, p.name)
        except ApiError as e:
            raise HTTPException(e.status, e.detail) from None

    @app.post("/api/keys/{kid}/rotate")
    def rotate(kid: str, request: Request):
        try:
            return api.keys.rotate(kid, 24, own(request, kid))
        except (KeyError, ValueError):
            raise HTTPException(409, "only an active key can be rotated") from None

    @app.delete("/api/keys/{kid}")
    def revoke(kid: str, request: Request):
        api.keys.revoke(kid, own(request, kid))
        return {"ok": True}
