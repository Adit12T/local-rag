"""Builds the /v1 application and the health and metrics endpoints next to it."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import time

from fastapi import Depends, FastAPI, File, Header, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.security import HTTPBearer
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import models as M
from .collections import Collections, clean_name, content_matches
from .db import Db
from .edge import Edge
from .engine import Ask, Engine
from .jobs import Jobs
from .keys import SCOPES, Keys
from .limits import Gate, Limiter
from .metrics import Metrics
from .problems import ApiError, Problem, not_found
from .webhooks import Webhooks

log = logging.getLogger("rag.api")
MAX_FILES = 20
KEEPALIVE_S = 15
MAX_CHUNK = 1024 * 1024

DESCRIPTION = """Ask questions about your own documents, with checked citations.

* **Authentication:** `Authorization: Bearer lrag_...` on every call. Create keys with `python -m rag keys create`.
* **Errors:** RFC 9457 problem details (`application/problem+json`) with a `code` and `retryable`. On 429 and 503, wait `Retry-After` seconds.
* **Request ids:** every response has `X-Request-ID`; use it for feedback and when you report a problem.
* **Safe retries:** send an `Idempotency-Key` when you add documents, create collections or start research.
* **OpenAI clients:** point them at `/v1`; the model `local-rag` answers from your documents.
"""


class Api:
    """Everything /v1 needs, reachable as app.state.api."""

    def __init__(self, ctx):
        cfg = ctx.cfg
        self.ctx, self.db, self.metrics = ctx, Db(cfg.data_dir / "api.sqlite"), Metrics()

        def audit(user, action, resource="", decision="ok", detail=None):
            if ctx.auth is not None:
                ctx.auth.audit(user, action, resource, decision, detail)
        self.audit = audit
        self.keys = Keys(self.db, ctx.auth, audit)
        self.limiter = Limiter(cfg, self.db)
        self.gate = Gate(cfg.api_generation_slots, cfg.api_queue_size, cfg.api_queue_wait_s)
        self.collections = Collections(ctx, self.db)
        self.webhooks = Webhooks(cfg, self.db, self.metrics)
        self.jobs = Jobs(cfg, self.db, self.collections, self.webhooks, self.metrics)
        self.engine = Engine(ctx, self.db, self.limiter, self.gate, self.collections, self.metrics)
        self.metrics.active.set_function(lambda: self.gate.busy)
        self.metrics.queue.set_function(lambda: len(self.gate.waiting))
        self.metrics.queued_jobs.set_function(self.jobs.queued)
        self.metrics.documents.set_function(lambda: ctx.indexer.store.totals()[0])
        self.metrics.model_up.set_function(lambda: float(self.model_ok()))
        self.draining = False
        self._ping = (0.0, False)

    def start(self):
        self.db.run("DELETE FROM usage WHERE ts<?", time.time() - 400 * 86400)
        self.db.run("DELETE FROM idempotency WHERE body IS NULL OR created<?", time.time() - 86400)
        self.jobs.start()
        self.webhooks.start()

    def stop(self, grace_s: float = 20):
        self.draining = True
        self.gate.close(grace_s)
        self.jobs.close()
        self.webhooks.close()

    def model_ok(self) -> bool:
        at, ok = self._ping
        if time.monotonic() - at > 5:
            ping = getattr(self.ctx.llm, "ping", None)
            ok = bool(ping()) if ping else True
            self._ping = (time.monotonic(), ok)
        return ok

    # ---------- Idempotency-Key (draft-ietf-httpapi-idempotency-key-header) ----------

    def once(self, key, idem: str | None, fingerprint: str, status: int, make) -> Response:
        """Run `make()` once per Idempotency-Key and replay its response for 24 hours."""
        if idem is None:
            return JSONResponse(make(), status)
        now = time.time()
        with self.db.lock:
            self.db.run("DELETE FROM idempotency WHERE created<?", now - 86400)
            row = self.db.one("SELECT * FROM idempotency WHERE key_id=? AND idem=?", key.id, idem)
            if row is None:
                self.db.run("INSERT INTO idempotency (key_id, idem, fingerprint, created) VALUES (?,?,?,?)",
                            key.id, idem, fingerprint, now)
        if row is not None:
            if row["fingerprint"] != fingerprint:
                raise ApiError(422, "idempotency_mismatch", "This Idempotency-Key was used for a different request.")
            if row["body"] is None:
                raise ApiError(409, "conflict", "The first request with this Idempotency-Key is still running.",
                               {"Retry-After": "1"})
            return Response(row["body"], row["status"], {"Idempotent-Replayed": "true"}, "application/json")
        try:
            body = json.dumps(make())
        except BaseException:  # nothing was created: the same key may be used again
            self.db.run("DELETE FROM idempotency WHERE key_id=? AND idem=?", key.id, idem)
            raise
        self.db.run("UPDATE idempotency SET status=?, body=? WHERE key_id=? AND idem=?", status, body, key.id, idem)
        return Response(body, status, media_type="application/json")


def page(items: list[dict], cursor: str | None, limit: int) -> dict:
    """Keyset paging over items sorted by id: stable while things are added and removed."""
    if cursor:
        try:
            after = base64.b64decode(cursor.encode(), b"-_", validate=True).decode()
        except (ValueError, UnicodeError):
            raise ApiError(400, "invalid_request", "The cursor is not valid.") from None
        items = [i for i in items if i["id"] > after]
    more = len(items) > limit
    items = items[:limit]
    return {"data": items, "next_cursor": base64.urlsafe_b64encode(items[-1]["id"].encode()).decode() if more else None}


def sse(event: str | None, data, id_: int | None = None) -> str:
    return (f"id: {id_}\n" if id_ is not None else "") + (f"event: {event}\n" if event else "") + \
        f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n"


SSE_HEADERS = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}


async def follow(run, request: Request):
    """The run's events; None as a keep-alive. Cancels the run when the client goes away."""
    quiet = time.monotonic()
    try:
        while True:
            ev = await run_in_threadpool(run.next, 0.5)
            if ev is None:
                if await request.is_disconnected():
                    return
                if time.monotonic() - quiet > KEEPALIVE_S:
                    quiet = time.monotonic()
                    yield None
                continue
            quiet = time.monotonic()
            yield ev
            if ev["type"] in ("done", "error"):
                return
    finally:
        run.cancelled.set()


def build(api: Api) -> FastAPI:
    ctx, cfg = api.ctx, api.ctx.cfg
    errors = {c: {"model": Problem, "content": {"application/problem+json": {}}, "description": d} for c, d in (
        (400, "Not a valid request"), (401, "No valid key"), (403, "The key lacks a scope or permission"),
        (404, "Does not exist, or not visible to this key"), (405, "Method not allowed"), (409, "Conflict"),
        (413, "Too large"), (422, "Not a valid request"), (429, "Rate limit or quota; see Retry-After"),
        (503, "Busy or model down; see Retry-After"))}
    app = FastAPI(title="local-rag API", version="1.0.0", description=DESCRIPTION, docs_url=None, redoc_url=None,
                  responses=errors, dependencies=[Depends(HTTPBearer(auto_error=False, description="lrag_... API key"))])

    def rid(request: Request) -> str:
        return request.state.request_id

    @app.exception_handler(ApiError)
    async def on_api_error(request: Request, e: ApiError):
        if e.status == 503:
            api.metrics.rejected.labels("overloaded").inc()
        elif e.status == 429:
            api.metrics.rejected.labels("quota" if e.code == "quota_exceeded" else "concurrency").inc()
        return e.response(rid(request))

    @app.exception_handler(RequestValidationError)
    async def on_invalid(request: Request, e: RequestValidationError):
        found = [{"field": ".".join(str(x) for x in i["loc"][1:]) or str(i["loc"][0]), "message": i["msg"]}
                 for i in e.errors()[:20]]  # never echo the input back
        text = "; ".join(f"{f['field']}: {f['message']}" for f in found[:3])
        return ApiError(422, "invalid_request", text, errors=found).response(rid(request))

    @app.exception_handler(StarletteHTTPException)
    async def on_http(request: Request, e: StarletteHTTPException):
        code = {404: "not_found", 413: "too_large"}.get(e.status_code, "invalid_request")
        return ApiError(e.status_code, code, str(e.detail), dict(e.headers or {})).response(rid(request))

    def need(scope: str):
        def check(request: Request):
            key = request.state.key
            if scope not in key.scopes:
                api.metrics.rejected.labels("scope").inc()
                raise ApiError(403, "forbidden", f"This key does not have the scope {scope!r}.")
            return key
        check.scope = scope  # read by the test that every route declares one
        return Depends(check)

    def anyone(request: Request):
        return request.state.key
    anyone.scope = "any"

    Idem = Header(default=None, alias="Idempotency-Key", min_length=1, max_length=128, pattern=r"^[\x21-\x7e]+$")
    Limit, Cursor = Query(default=50, ge=1, le=200), Query(default=None, max_length=200)

    def fp(request: Request, *parts) -> str:
        return hashlib.sha256(json.dumps([request.method, request.url.path, *parts], sort_keys=True).encode()).hexdigest()

    # ---------------- questions ----------------

    @app.post("/query", response_model=M.Answer, tags=["Questions"], responses={
        200: {"content": {"text/event-stream": {}}}, 502: errors[503], 504: errors[503]})
    def query(body: M.QueryBody, request: Request, key=need("query")):
        """Answer a question from the documents, with a checked quote behind every citation."""
        run = api.engine.start(Ask(
            body.question, [t.model_dump() for t in body.history][-cfg.history_turns * 2:], body.collections, body.documents,
            body.mode, body.max_tokens, body.temperature, body.include_contexts, body.cache, body.allow_degraded),
            key, rid(request), request.state.rec)
        if not body.stream:
            return JSONResponse(M.Answer(**run.result()).model_dump())

        async def stream():
            n = 0
            yield "retry: 3000\n\n"
            async for ev in follow(run, request):
                n += 1
                if ev is None:
                    yield ": keep-alive\n\n"
                elif ev["type"] == "error":
                    yield sse("error", ev["error"].body(run.id), n)
                elif ev["type"] == "done":
                    yield sse("done", M.Answer(**ev["response"]).model_dump(), n)
                elif "text" in ev:
                    yield sse(ev["type"], {"text": ev["text"]}, n)
                else:
                    yield sse(ev["type"], ev["data"], n)
        return StreamingResponse(stream(), media_type="text/event-stream", headers=SSE_HEADERS)

    @app.post("/search", response_model=M.SearchResult, tags=["Questions"])
    def search(body: M.SearchBody, request: Request, key=need("search")):
        """Find passages without the language model."""
        f = api.engine.filters(key, body.collections, body.documents)
        try:
            res = api.engine.search(body.query, f, k=body.top_k, mode=body.mode, rerank=body.rerank)
        except Exception as e:
            from ..ollama_client import OllamaError
            if isinstance(e, OllamaError):
                raise ApiError(503, "model_unavailable", "The embedding model cannot be reached right now.",
                               {"Retry-After": "15"}) from None
            raise
        return {"request_id": rid(request), "grade": res["grade"], "degraded": res["degraded"], "results": [
            api.engine.source({**h, "n": i, "path": h["source"]}, h["text"]) for i, h in enumerate(res["hits"], 1)]}

    @app.post("/feedback", status_code=204, tags=["Questions"])
    def feedback(body: M.FeedbackBody, key=need("query")):
        """Rate an answer (thumbs up / down). Shows up in the Eval tab."""
        if not api.db.one("SELECT 1 FROM usage WHERE id=? AND key_id=?", body.request_id, key.id):
            raise not_found("request for this key")
        store = ctx.extras.get("eval_store")
        if store is None:
            raise ApiError(404, "not_found", "Feedback is not available on this server.")
        store.feedback(body.request_id, key.owner, 1 if body.rating == "up" else -1, body.comment)
        return Response(status_code=204)

    # ---------------- collections and documents ----------------

    @app.get("/collections", response_model=M.CollectionPage, tags=["Documents"])
    def list_collections(limit: int = Limit, cursor: str | None = Cursor, key=need("documents:read")):
        return page(api.collections.visible(key.principal), cursor, limit)

    @app.post("/collections", status_code=201, response_model=M.Collection, tags=["Documents"])
    def new_collection(body: M.CollectionBody, request: Request, idem: str | None = Idem, key=need("documents:write")):
        def make():
            c = api.collections.create(body.name.strip(), body.groups, key.principal)
            api.audit(key.owner, "collection.create", c["id"], "ok", {"key": key.id, "groups": body.groups})
            return M.Collection(**c).model_dump()
        return api.once(key, idem, fp(request, body.model_dump()), 201, make)

    @app.get("/collections/{collection_id}", response_model=M.Collection, tags=["Documents"])
    def get_collection(collection_id: str, key=need("documents:read")):
        return api.collections.get(collection_id, key.principal)

    @app.patch("/collections/{collection_id}", response_model=M.Collection, tags=["Documents"])
    def patch_collection(collection_id: str, body: M.CollectionPatch, key=need("documents:write")):
        c = api.collections.update(collection_id, key.principal, body.name, body.groups)
        api.audit(key.owner, "collection.change", collection_id, "ok", {"key": key.id, "groups": body.groups})
        return c

    @app.delete("/collections/{collection_id}", status_code=204, tags=["Documents"])
    def delete_collection(collection_id: str, key=need("documents:write")):
        """Delete a collection and all its documents."""
        api.collections.delete(collection_id, key.principal)
        api.audit(key.owner, "collection.delete", collection_id, "ok", {"key": key.id})
        return Response(status_code=204)

    @app.get("/collections/{collection_id}/documents", response_model=M.DocumentPage, tags=["Documents"])
    def list_documents(collection_id: str, limit: int = Limit, cursor: str | None = Cursor, key=need("documents:read")):
        return page(api.collections.documents(collection_id, key.principal), cursor, limit)

    def checked_name(raw: str) -> str:
        name = clean_name(raw)
        ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
        if not name or ext not in cfg.extensions:
            raise ApiError(400, "invalid_request", f"{name or 'file'}: this file type is not accepted "
                                                   f"({', '.join(sorted(cfg.extensions))}).")
        return name

    def submit(key, idem, request, cid: str, jid: str, files: list[dict], digests: list) -> Response:
        try:
            if len({f["name"].lower() for f in files}) != len(files):
                raise ApiError(400, "invalid_request", "Two documents in this request have the same name.")
            used = []

            def make():
                used.append(1)
                api.audit(key.owner, "document.add", cid, "ok", {"key": key.id, "job": jid, "files": len(files)})
                return M.Job(**api.jobs.add(jid, key, cid, files)).model_dump()
            res = api.once(key, idem, fp(request, digests), 202, make)
        except BaseException:
            api.jobs.discard(jid)
            raise
        if not used:  # a replay: this copy of the files is not needed
            api.jobs.discard(jid)
        res.headers["Location"] = f"/v1/jobs/{json.loads(res.body)['id']}"
        return res

    @app.post("/collections/{collection_id}/documents", status_code=202, response_model=M.Job, tags=["Documents"])
    def add_files(collection_id: str, request: Request, files: list[UploadFile] = File(...), idem: str | None = Idem,
                  key=need("documents:write")):
        """Upload files. Returns a job; the documents can be searched when it has succeeded.
        A document with the same name is replaced; identical content is not indexed twice."""
        api.collections.writable(collection_id, key.principal)
        if len(files) > MAX_FILES:
            raise ApiError(400, "invalid_request", f"At most {MAX_FILES} files per request.")
        limit = int(cfg.max_file_mb * 1024 * 1024)
        jid, d = api.jobs.new_dir()
        saved, digests = [], []
        try:
            for i, f in enumerate(files):
                name, sha, size = checked_name(f.filename or ""), hashlib.sha256(), 0
                with (d / str(i)).open("wb") as out:
                    while block := f.file.read(MAX_CHUNK):
                        if not size and not content_matches("." + name.rsplit(".", 1)[-1].lower(), block):
                            raise ApiError(400, "invalid_request", f"{name}: the content does not match the file type.")
                        size += len(block)
                        if size > limit:
                            raise ApiError(413, "too_large", f"{name}: larger than {cfg.max_file_mb:g} MB.")
                        sha.update(block)
                        out.write(block)
                if not size:
                    raise ApiError(400, "invalid_request", f"{name}: the file is empty.")
                saved.append({"file": str(i), "name": name})
                digests.append([name, sha.hexdigest()])
        except BaseException:
            api.jobs.discard(jid)
            raise
        return submit(key, idem, request, collection_id, jid, saved, digests)

    @app.post("/collections/{collection_id}/texts", status_code=202, response_model=M.Job, tags=["Documents"])
    def add_texts(collection_id: str, body: M.TextDocuments, request: Request, idem: str | None = Idem,
                  key=need("documents:write")):
        """Add documents as text, for example `{"documents": [{"name": "faq.md", "text": "..."}]}`."""
        api.collections.writable(collection_id, key.principal)
        names = [checked_name(t.name) for t in body.documents]
        jid, d = api.jobs.new_dir()
        try:
            for i, t in enumerate(body.documents):
                (d / str(i)).write_bytes(t.text.encode("utf-8", "replace"))
        except BaseException:
            api.jobs.discard(jid)
            raise
        return submit(key, idem, request, collection_id, jid, [{"file": str(i), "name": n} for i, n in enumerate(names)],
                      body.model_dump())

    @app.get("/documents/{document_id}", response_model=M.Document, tags=["Documents"])
    def get_document(document_id: str, key=need("documents:read")):
        return api.collections.document(document_id, key.principal)[0]

    @app.get("/documents/{document_id}/text", response_model=dict, tags=["Documents"])
    def get_text(document_id: str, key=need("documents:read")):
        """The document as its indexed passages."""
        info, path = api.collections.document(document_id, key.principal)
        return {"id": info["id"], "name": info["name"], "chunks": ctx.indexer.chunks(path, limit=400)}

    @app.delete("/documents/{document_id}", status_code=204, tags=["Documents"])
    def delete_document(document_id: str, key=need("documents:write")):
        api.collections.delete_document(document_id, key.principal)
        api.audit(key.owner, "document.delete", document_id, "ok", {"key": key.id})
        return Response(status_code=204)

    # ---------------- jobs ----------------

    @app.get("/jobs", response_model=M.JobPage, tags=["Jobs"])
    def list_jobs(status: str | None = Query(default=None, max_length=20), limit: int = Limit, cursor: str | None = Cursor,
                  key=need("documents:read")):
        return page(api.jobs.list(key, status), cursor, limit)

    @app.get("/jobs/{job_id}", response_model=M.Job, tags=["Jobs"])
    def get_job(job_id: str, response: Response, key=need("documents:read")):
        job = api.jobs.get(job_id, key)
        if job["status"] in ("queued", "running"):
            response.headers["Retry-After"] = "2"
        return job

    @app.post("/jobs/{job_id}/cancel", response_model=M.Job, tags=["Jobs"])
    def cancel_job(job_id: str, key=need("documents:write")):
        """Stop a job. Documents it already added stay."""
        return api.jobs.cancel(job_id, key)

    # ---------------- research ----------------

    def researcher(key):
        r = ctx.extras.get("research")
        if r is None:
            raise ApiError(404, "not_found", "Research is not available on this server.")
        if not key.full:  # research runs with its owner's rights, so the key must have all of them
            raise ApiError(403, "forbidden", "Research needs a key with its owner's full access (no group limit; "
                                             "for an admin's key, the admin scope).")
        return r

    def research_view(j: dict) -> dict:
        return {"id": j["id"], "question": j["question"], "status": j["status"], "report": j.get("report"),
                "error": j.get("error"), "created": j["created"]}

    def own_research(key, jid: str):
        r = researcher(key)
        j = r.store.get(jid)
        if j is None or (j["owner"] != key.principal.name and "admin" not in key.scopes):
            raise not_found("research job")
        return r, j

    @app.post("/research", status_code=202, response_model=M.Research, tags=["Research"])
    def start_research(body: M.ResearchBody, request: Request, idem: str | None = Idem, key=need("research")):
        """Research a question in the background: plan, search, collect quotes, write a cited report."""
        r = researcher(key)
        api.limiter.quota(key)
        roots = api.collections.roots(body.collections, key.principal)

        def make():
            if len(r.running) >= 2:
                raise ApiError(429, "rate_limited", "Two research jobs are already running.", {"Retry-After": "60"})
            jid = r.store.create(key.principal.name, body.question.strip(), {
                "web": False, "roots": roots or None, "files": None, "auto_approve": True,
                "budget": {"searches": body.max_searches, "seconds": body.max_minutes * 60}})
            api.audit(key.owner, "research.start", jid, "ok", {"key": key.id})
            r.start(jid, key.principal.name)
            return M.Research(**research_view(r.store.get(jid))).model_dump()
        return api.once(key, idem, fp(request, body.model_dump()), 202, make)

    @app.get("/research/{research_id}", response_model=M.Research, tags=["Research"])
    def get_research(research_id: str, key=need("research")):
        return research_view(own_research(key, research_id)[1])

    @app.post("/research/{research_id}/cancel", response_model=M.Research, tags=["Research"])
    def cancel_research(research_id: str, key=need("research")):
        r, j = own_research(key, research_id)
        if research_id in r.running:
            r.running[research_id].set()
        elif j["status"] not in ("done", "failed"):
            r.store.update(research_id, status="cancelled")
        return research_view(r.store.get(research_id))

    # ---------------- keys, usage, webhooks ----------------

    @app.get("/me", response_model=dict, tags=["Account"])
    def me(key=Depends(anyone)):
        """What this key is and may do."""
        return api.keys.get(key.id) | {"effective_scopes": sorted(key.scopes)}

    @app.get("/usage", response_model=list[M.UsageDay], tags=["Account"])
    def usage(days: int = Query(default=30, ge=1, le=366), key=Depends(anyone)):
        """Requests and tokens per day (UTC): this key's, or everyone's with the admin scope."""
        return usage_rows(api, days, None if "admin" in key.scopes else key.id)

    @app.get("/keys", response_model=list[M.Key], tags=["Account"])
    def list_keys(key=need("admin")):
        return api.keys.list()

    @app.post("/keys", status_code=201, response_model=M.NewKey, tags=["Account"])
    def new_key(body: M.KeyBody, key=need("admin")):
        """The secret is in `key`, once. (No Idempotency-Key here: replaying it would mean storing the secret.)"""
        return create_key(api, body, body.owner or key.owner, key.owner)

    @app.post("/keys/{key_id}/rotate", status_code=201, response_model=M.NewKey, tags=["Account"])
    def rotate_key(key_id: str, overlap_hours: float = Query(default=24, ge=0, le=720), key=need("admin")):
        """A new secret with the same settings; the old one works for `overlap_hours` more."""
        try:
            return api.keys.rotate(key_id, overlap_hours, key.owner)
        except KeyError:
            raise not_found("active key") from None
        except ValueError as e:
            raise ApiError(409, "conflict", str(e)) from None

    @app.delete("/keys/{key_id}", status_code=204, tags=["Account"])
    def revoke_key(key_id: str, key=need("admin")):
        if not api.keys.revoke(key_id, key.owner):
            raise not_found("active key")
        return Response(status_code=204)

    @app.get("/webhooks", response_model=list[M.Webhook], tags=["Account"])
    def list_webhooks(key=need("webhooks")):
        return api.webhooks.list(key.owner)

    @app.post("/webhooks", status_code=201, response_model=M.NewWebhook, tags=["Account"])
    def new_webhook(body: M.WebhookBody, key=need("webhooks")):
        """Get a signed POST (Standard Webhooks) when one of your jobs finishes."""
        if len(api.webhooks.list(key.owner)) >= 10:
            raise ApiError(409, "conflict", "At most 10 webhooks.")
        w = api.webhooks.create(key.owner, body.url, body.events)
        api.audit(key.owner, "webhook.create", w["id"], "ok", {"key": key.id, "url": body.url})
        return w

    @app.delete("/webhooks/{webhook_id}", status_code=204, tags=["Account"])
    def delete_webhook(webhook_id: str, key=need("webhooks")):
        if not api.webhooks.delete(key.owner, webhook_id):
            raise not_found("webhook")
        return Response(status_code=204)

    from .openai_compat import install
    install(app, api, need, errors)
    return app


def usage_rows(api: Api, days: int, key_id: str | None, owner: str | None = None) -> list[dict]:
    return api.db.all(
        "SELECT strftime('%Y-%m-%d', ts, 'unixepoch') day, key_id, COUNT(*) requests, SUM(COALESCE(status,0)>=400) errors,"
        " SUM(cached) cached, SUM(input) input_tokens, SUM(output) output_tokens FROM usage"
        " WHERE ts>=? AND (? IS NULL OR key_id=?) AND (? IS NULL OR owner=?) GROUP BY day, key_id ORDER BY day DESC, key_id",
        time.time() - days * 86400, key_id, key_id, owner, owner)


def create_key(api: Api, body: M.KeyBody, owner: str, by: str) -> dict:
    try:
        return api.keys.create(body.name, owner, body.scopes, body.groups, body.expires_days or None,
                               {"requests_per_minute": body.requests_per_minute, "tokens_per_day": body.tokens_per_day,
                                "concurrent": body.concurrent}, by)
    except ValueError as e:
        raise ApiError(400, "invalid_request", str(e)) from None


class Mount:
    """Sends /v1, the health probes and /metrics to their own apps, before any of the UI's middleware."""

    def __init__(self, app, v1, ops):
        self.app, self.v1, self.ops = app, v1, ops

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope["path"]
            if path == "/v1" or path.startswith("/v1/"):
                return await self.v1({**scope, "root_path": scope.get("root_path", "") + "/v1"},
                                     receive, send)
            if path in ("/livez", "/readyz", "/startupz", "/metrics"):
                return await self.ops(scope, receive, send)
        return await self.app(scope, receive, send)


def ops_app(api: Api) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/livez")
    async def livez():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        checks = {"accepting": not api.draining}
        try:
            api.db.run("DELETE FROM idempotency WHERE created<0")  # a write, without changing anything
            checks["database"] = True
        except Exception:
            checks["database"] = False
        try:
            api.ctx.indexer.col.count()
            checks["vectors"] = True
        except Exception:
            checks["vectors"] = False
        checks["model"] = api.model_ok()
        ok = all(checks.values())
        return JSONResponse({"status": "ok" if ok else "unavailable", "checks": checks}, 200 if ok else 503)

    @app.get("/startupz")
    def startupz():
        """200 once the first pass over the documents is done."""
        ok = api.ctx.indexer.last_sync is not None
        return JSONResponse({"status": "ok" if ok else "indexing"}, 200 if ok else 503)

    @app.get("/metrics")
    def metrics(request: Request):
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        key = api.keys.authenticate(token.strip()) if scheme.lower() == "bearer" else None
        if key is None:
            return PlainTextResponse("a key with the metrics scope is required\n", 401, {"WWW-Authenticate": "Bearer"})
        if "metrics" not in key.scopes:   # a valid key without the scope: forbidden, as on every /v1 route
            return PlainTextResponse("this key does not have the metrics scope\n", 403)
        return Response(api.metrics.text(), media_type="text/plain; version=0.0.4; charset=utf-8")
    return app


def install(app: FastAPI, ctx, hosts: list[str]) -> Api:
    api = Api(ctx)
    v1 = build(api)
    cfg = ctx.cfg
    edge = Edge(v1, api.keys, api.limiter, api.db, api.metrics,
                int(MAX_FILES * cfg.max_file_mb * 1024 * 1024) + 1024 * 1024, {"/openapi.json"})
    app.add_middleware(Mount, v1=TrustedHostMiddleware(edge, allowed_hosts=hosts),
                       ops=TrustedHostMiddleware(ops_app(api), allowed_hosts=hosts))
    app.state.api, app.state.v1 = api, v1
    ctx.extras["api"] = api
    return api


__all__ = ["Api", "install", "SCOPES"]
