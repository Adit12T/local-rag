"""The outermost layer of /v1 (plain ASGI): who is calling, how much they send, how often, and the record of it.

Runs before the request body is read, so a caller without a key cannot make the server parse an upload.
"""
from __future__ import annotations

import json
import logging
import time
import uuid

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders

from .problems import ApiError

log = logging.getLogger("rag.api")
JSON_LIMIT = 1024 * 1024


class Edge:
    def __init__(self, app, keys, limiter, db, metrics, upload_limit: int, public: set[str]):
        self.app, self.keys, self.limiter, self.db, self.metrics = app, keys, limiter, db, metrics
        self.upload_limit, self.public = upload_limit, public

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid, t0 = "req_" + uuid.uuid4().hex, time.time()
        headers = Headers(scope=scope)
        rec = {"cached": 0}
        state = {"status": 0, "extra": {}, "started": False}
        scope["state"] = {**scope.get("state", {}), "request_id": rid, "rec": rec, "key": None}

        async def out(message):
            if message["type"] == "http.response.start":
                state["status"], state["started"] = message["status"], True
                h = MutableHeaders(scope=message)
                h["X-Request-ID"] = rid
                h["X-Content-Type-Options"] = "nosniff"
                h.setdefault("Cache-Control", "no-store")
                for k, v in state["extra"].items():
                    h[k] = v
            await send(message)

        key = None
        try:
            path = scope["path"].removeprefix(scope.get("root_path", ""))
            if path not in self.public:
                scheme, _, token = headers.get("authorization", "").partition(" ")
                if scheme.lower() == "bearer":
                    key = await run_in_threadpool(self.keys.authenticate, token.strip())
                if key is None:
                    self.metrics.rejected.labels("no_key").inc()
                    raise ApiError(401, "unauthorized", "Send a valid key: Authorization: Bearer lrag_...",
                                   {"WWW-Authenticate": "Bearer"})
                scope["state"]["key"] = key
                ok, state["extra"], wait = self.limiter.request(key)
                if not ok:
                    self.metrics.rejected.labels("rate").inc()
                    raise ApiError(429, "rate_limited", "This key sends too many requests.",
                                   {"Retry-After": str(int(wait) + 1)})
            multipart = headers.get("content-type", "").lower().startswith("multipart/form-data")
            limit = self.upload_limit if multipart and path.endswith("/documents") else JSON_LIMIT
            size = headers.get("content-length", "")
            if size.isdigit() and int(size) > limit:
                raise ApiError(413, "too_large", f"At most {limit} bytes here.")
            seen = 0

            async def counted():  # Content-Length may be missing or wrong: count what really arrives
                nonlocal seen
                message = await receive()
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise HTTPException(413, f"At most {limit} bytes here.")
                return message

            await self.app(scope, counted, out)
        except ApiError as e:
            if e.status == 503:
                self.metrics.rejected.labels("overloaded").inc()
            await e.response(rid)(scope, receive, out)
        except Exception:
            log.exception("%s crashed", rid)
            if not state["started"]:
                await ApiError(500, "internal", "Something went wrong.").response(rid)(scope, receive, out)
        finally:
            route = getattr(scope.get("route"), "path", None) or "unmatched"
            ms = round((time.time() - t0) * 1000)
            self.metrics.requests.labels(route, scope["method"], str(state["status"])).inc()
            self.metrics.duration.labels(route).observe(ms / 1000)
            if key is not None:
                try:
                    self.db.run("INSERT INTO usage (id, ts, key_id, owner, route, status, ms, cached) VALUES (?,?,?,?,?,?,?,?)"
                                " ON CONFLICT(id) DO UPDATE SET route=excluded.route, status=excluded.status,"
                                " ms=excluded.ms, cached=excluded.cached",
                                rid, t0, key.id, key.owner, route, state["status"], ms, rec["cached"])
                except Exception:
                    log.exception("could not record usage")
            # One JSON line per request; never the question, the answer or the key itself.
            log.info(json.dumps({"request_id": rid, "key": key.id if key else None, "method": scope["method"],
                                 "route": route, "status": state["status"], "ms": ms, "cached": bool(rec["cached"])}))
