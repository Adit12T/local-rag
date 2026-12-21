"""Web UI + API. Starts the initial sync and the file watcher.

Mode-specific routes (Search Lab, Data, Research, Code, Eval, Support, Admin) live in their own
modules and share one AppContext, so access control and logging apply to all of them.
"""
import hmac
import json
import logging
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .access import SYSTEM, AccessPolicy, user_group
from .chats import ChatStore
from .config import Config
from .context import AppContext
from .index import Indexer
from .ocr import Ocr
from .pipeline import Pipeline
from .reranker import Reranker
from .watcher import Watcher

log = logging.getLogger("rag.server")
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_FILES = 10
SESSION_COOKIE = "rag_session"
OPEN_PATHS = {"/api/login", "/api/me", "/api/logout"}  # reachable without a session
CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
       "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")


def safe_name(raw: str | None) -> str:
    """A plain file name: no folders, no hidden files, only ordinary characters."""
    name = str(raw or "").replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^\w.\- ()]+", "_", name).strip(" ._")[:120]
    return name


class Filters(BaseModel):
    roots: list[str] = Field(default_factory=list, max_length=50)
    exts: list[str] = Field(default_factory=list, max_length=50)
    files: list[str] = Field(default_factory=list, max_length=50)  # chat only with these documents


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[dict] = Field(default_factory=list, max_length=200)
    conversation_id: str | None = Field(default=None, max_length=64)
    filters: Filters = Filters()
    web_query: str | None = Field(default=None, max_length=200)  # set only after the user approves a web search
    mode: str = Field(default="ask", pattern=r"^(ask|support)$")


class Login(BaseModel):
    user: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


def _build_policy(cfg: Config, auth, upload_dir) -> AccessPolicy:
    rules = []
    if auth is not None:
        if not auth.seeded() and cfg.access_rules:
            seed = AccessPolicy(True, cfg.access_rules)  # validates and resolves paths
            auth.set_rules(seed.rules)
        rules = auth.rules()
    return AccessPolicy(cfg.access_control, rules, cfg.default_groups, upload_dir)


def open_index_like_server(cfg: Config, indexer: Indexer):
    """For command-line tools that sync the index: the same folders and access labels as the server.
    Without this a sync would forget uploads and label every file as readable by everyone."""
    from types import SimpleNamespace
    auth = None
    if cfg.access_control:
        from .auth import Auth
        auth = Auth(cfg.data_dir / "auth.sqlite")
    uploads = (cfg.data_dir / "uploads").resolve() if cfg.uploads else None
    if uploads and uploads.is_dir() and uploads not in cfg.paths:
        cfg.paths.append(uploads)
    indexer.upload_dir = uploads
    indexer.policy = _build_policy(cfg, auth, uploads)
    if cfg.api:
        from .v1.collections import Collections
        from .v1.db import Db
        Collections(SimpleNamespace(cfg=cfg, indexer=indexer, policy=indexer.policy), Db(cfg.data_dir / "api.sqlite"))


def create_app(cfg: Config, llm, watch: bool = True) -> FastAPI:
    upload_dir = None
    if cfg.uploads:  # uploaded documents live in their own allowed folder inside data_dir
        upload_dir = (cfg.data_dir / "uploads").resolve()
        upload_dir.mkdir(parents=True, exist_ok=True)
        if upload_dir not in cfg.paths:
            cfg.paths.append(upload_dir)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    auth = None
    if cfg.access_control:
        from .auth import Auth
        auth = Auth(cfg.data_dir / "auth.sqlite", cfg.session_hours, cfg.session_idle_minutes)
        if auth.count_users() == 0:
            log.warning("access_control is on but there are no users yet. Create an admin with:\n"
                        "    python -m rag users add <name> --admin")
    reranker = Reranker(cfg.rerank_model, str(cfg.data_dir / "models"), cfg.rerank, cfg.rerank_revision)
    indexer = Indexer(cfg, llm, reranker, Ocr(cfg.ocr))
    media = indexer.media
    indexer.upload_dir = upload_dir
    indexer.policy = _build_policy(cfg, auth, upload_dir)
    chats = ChatStore(cfg.data_dir / "chats.sqlite") if cfg.save_chats else None
    pipeline = Pipeline(cfg, llm, indexer, reranker)
    ctx = AppContext(cfg, llm, indexer, pipeline, indexer.policy, auth, chats, upload_dir)
    app_settings = pipeline.settings()
    watcher = Watcher(indexer)

    def initial_sync():
        try:
            log.info("Initial sync finished: %s", indexer.sync())
        except Exception:
            log.exception("Initial sync failed")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if watch:
            watcher.start()  # start first so nothing changed during the sync is missed
            threading.Thread(target=initial_sync, daemon=True, name="rag-sync").start()
        if "api" in ctx.extras:
            ctx.extras["api"].start()
        yield
        if "api" in ctx.extras:
            await run_in_threadpool(ctx.extras["api"].stop)
        if watch:
            watcher.stop()

    app = FastAPI(title="Local RAG", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.indexer = indexer
    app.state.pipeline = pipeline
    app.state.ctx = ctx

    # Reject requests whose Host header is not ours: blocks DNS-rebinding attacks, where a
    # web page you visit points its own domain at 127.0.0.1 to read your files through this API.
    hosts = {"localhost", "127.0.0.1", cfg.host, *cfg.allowed_hosts} - {"0.0.0.0", "::"}
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=sorted(hosts))

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # scope["path"] is what the router matches; request.url is built from headers (CVE-2026-48710)
        path, method = request.scope["path"], request.method
        # 1. Same origin for writes: a web page you visit can send a plain form POST (for example a file
        #    upload) to this server. Browsers always send Origin on such requests: refuse foreign ones.
        if method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin is not None and urlsplit(origin).netloc != request.headers.get("host", ""):
                return JSONResponse({"error": "cross-origin request refused"}, status_code=403)
            if path == "/api/documents" and method == "POST":
                limit = MAX_UPLOAD_FILES * cfg.max_file_mb * 1024 * 1024 + 1024 * 1024
                size = request.headers.get("content-length")
                if not size or not size.isdigit() or int(size) > limit:
                    return JSONResponse({"error": f"upload too large (at most {cfg.max_file_mb:g} MB per file)"},
                                        status_code=413)
        # 2. Who is this? The server token (CLI / scripts) acts as the system admin.
        request.state.principal, request.state.csrf = None, None
        if path.startswith("/api/"):
            given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
            token_ok = bool(cfg.auth_token) and bool(given) and hmac.compare_digest(given.encode(),
                                                                                     cfg.auth_token.encode())
            if token_ok:
                request.state.principal = SYSTEM
            elif auth is not None:
                found = auth.session(request.cookies.get(SESSION_COOKIE))
                if found:
                    request.state.principal, request.state.csrf = found
                elif path not in OPEN_PATHS:
                    return JSONResponse({"error": "sign in first", "login": True}, status_code=401)
                # 3. CSRF: cookie-authenticated writes must echo the session's token.
                if found and method not in ("GET", "HEAD", "OPTIONS") and path not in OPEN_PATHS:
                    if not auth.csrf_ok(found[1], request.headers.get("x-csrf-token")):
                        return JSONResponse({"error": "missing or wrong CSRF token"}, status_code=403)
            elif cfg.auth_token:
                return JSONResponse({"error": "missing or wrong token"}, status_code=401)
            else:
                request.state.principal = SYSTEM
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    # ---------------- sign in ----------------

    @app.post("/api/login")
    def login(body: Login, request: Request):
        if auth is None:
            return {"user": "system", "admin": True, "access_control": False}
        ip = request.client.host if request.client else "?"
        user = body.user.lower()
        keys = ("ip:" + ip, f"u:{user}@{ip}")
        wait = max(auth.throttle.wait(*keys), auth.user_throttle.wait("u:" + user))
        if wait > 0:
            auth.audit(body.user.lower()[:64], "login", "", "throttled", {"ip": ip})
            return JSONResponse({"error": f"too many attempts; try again in {int(wait) + 1} s"}, status_code=429)
        p = auth.check_password(body.user, body.password)
        if p is None:
            auth.throttle.failed(*keys)
            auth.user_throttle.failed("u:" + user)
            auth.audit(body.user.lower()[:64], "login", "", "failed", {"ip": ip})
            return JSONResponse({"error": "wrong user name or password"}, status_code=401)
        auth.throttle.ok(*keys)
        auth.user_throttle.ok("u:" + user)
        auth.end_session(request.cookies.get(SESSION_COOKIE))  # never reuse an old session id
        sid, csrf = auth.create_session(p.name)
        auth.audit(p.name, "login", "", "ok", {"ip": ip})
        res = JSONResponse({"user": p.name, "groups": sorted(p.groups), "admin": p.admin, "csrf": csrf,
                            "access_control": True})
        res.set_cookie(SESSION_COOKIE, sid, httponly=True, samesite="strict", path="/",
                       secure=request.url.scheme == "https", max_age=int(cfg.session_hours * 3600))
        return res

    @app.post("/api/logout")
    def logout(request: Request):
        if auth is not None:
            found = auth.session(request.cookies.get(SESSION_COOKIE))
            auth.end_session(request.cookies.get(SESSION_COOKIE))
            if found:
                auth.audit(found[0].name, "logout")
        res = JSONResponse({"ok": True})
        res.delete_cookie(SESSION_COOKIE, path="/")
        return res

    @app.get("/api/me")
    def me(request: Request):
        p = ctx.principal(request)
        if auth is not None and request.state.principal is None:
            return JSONResponse({"error": "sign in first", "login": True, "setup_needed": auth.count_users() == 0},
                                status_code=401)
        modes = set(ctx.extras.get("modes", []))
        if not p.admin:
            modes.discard("admin")
            if "evaluator" not in p.groups:
                modes.discard("eval")
        return {"user": p.name, "groups": sorted(p.groups), "admin": p.admin, "csrf": request.state.csrf,
                "access_control": cfg.access_control, "modes": sorted(modes)}

    # ---------------- index ----------------

    @app.get("/api/status")
    def status(request: Request):
        p = ctx.principal(request)
        return {**indexer.status(p if cfg.access_control else None), "pipeline": app_settings}

    @app.post("/api/rescan")
    def rescan(request: Request):
        if cfg.access_control:
            ctx.require_admin(request)
        threading.Thread(target=indexer.sync, daemon=True).start()
        return {"started": True}

    @app.get("/api/search")
    def search(request: Request, q: str, mode: str | None = None, k: int | None = None):
        """Retrieval only, with per-retriever scores: for debugging and tuning."""
        if mode not in (None, "hybrid", "dense", "keyword"):
            raise HTTPException(400, "mode must be hybrid, dense or keyword")
        f = ctx.filters(ctx.principal(request))
        return indexer.search(q[:1000], k=min(k or cfg.top_k, 50), mode=mode, acl=f.get("acl"))

    # ---------------- documents ----------------

    def user_upload_dir(request: Request) -> Path | None:
        if not upload_dir:
            return None
        if not cfg.access_control:
            return upload_dir
        d = upload_dir / ctx.principal(request).name  # private to the user (label user:<name>)
        d.mkdir(parents=True, exist_ok=True)
        return d

    @app.get("/api/documents")
    def documents(request: Request):
        p = ctx.principal(request)
        return {"documents": indexer.documents(p if cfg.access_control else None), "uploads": bool(upload_dir),
                "max_mb": cfg.max_file_mb, "extensions": sorted(cfg.extensions)}

    @app.post("/api/documents")
    def upload(request: Request, files: list[UploadFile] = File(...)):
        target_dir = user_upload_dir(request)
        if not target_dir:
            return JSONResponse({"error": "uploads are turned off (uploads in config.yaml)"}, status_code=403)
        if len(files) > MAX_UPLOAD_FILES:
            return JSONResponse({"error": f"at most {MAX_UPLOAD_FILES} files at a time"}, status_code=400)
        limit, results = int(cfg.max_file_mb * 1024 * 1024), []
        for f in files:
            name = safe_name(f.filename)
            ext = Path(name).suffix.lower()
            if not name or not Path(name).stem or ext not in cfg.extensions:
                results.append({"name": f.filename, "status": "rejected",
                                "detail": f"file type not supported ({ext or 'none'})"})
                continue
            tmp = target_dir / f".part-{uuid.uuid4().hex}"
            size, too_big = 0, False
            try:
                with tmp.open("wb") as out:
                    while block := f.file.read(1024 * 1024):
                        size += len(block)
                        if size > limit:
                            too_big = True
                            break
                        out.write(block)
                if too_big or size == 0:
                    results.append({"name": name, "status": "rejected",
                                    "detail": "empty file" if size == 0 else f"larger than {cfg.max_file_mb:g} MB"})
                    continue
                target, n = target_dir / name, 1
                while target.exists():
                    target, n = target_dir / f"{Path(name).stem} ({n}){ext}", n + 1
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
            status = indexer.index_file(target)
            chunks = next((d["chunks"] for d in indexer.documents() if d["path"] == str(target)), 0)
            results.append({"name": target.name, "path": str(target), "status": status, "chunks": chunks})
            ctx.audit(request, "upload", str(target), "ok", {"bytes": size, "status": status})
            log.info("uploaded %s (%d bytes, %s)", target, size, status)
        return {"results": results}

    @app.delete("/api/documents")
    def delete_document(request: Request, path: str):
        real = Path(path).resolve()
        p = ctx.principal(request)
        own = user_upload_dir(request)
        ok_dir = upload_dir and (real.parent == own or (p.admin and str(real).startswith(str(upload_dir) + "/")))
        if not ok_dir or not real.is_file():
            ctx.audit(request, "delete", path, "denied")
            return JSONResponse({"error": "only uploaded documents can be deleted here"}, status_code=404)
        real.unlink()
        indexer.remove_path(real)
        ctx.audit(request, "delete", str(real))
        return {"deleted": str(real)}

    @app.get("/api/source")
    def source(request: Request, path: str):
        """A whole indexed document as its chunks, for the source viewer (quote highlighting)."""
        p = ctx.principal(request)
        if path not in set(indexer.store.paths()) or not indexer.can_read(p, path):
            return JSONResponse({"error": "not found"}, status_code=404)  # same answer for "forbidden"
        return {"path": path, "name": Path(path).name, "chunks": indexer.chunks(path, limit=400)}

    @app.get("/api/asset")
    def asset(request: Request, path: str, id: str):
        """An image extracted from (or being) an indexed document, for thumbnails. Access-checked."""
        p = ctx.principal(request)
        if media is None or not re.fullmatch(r"[0-9a-f]{24}", id) or path not in set(indexer.store.paths()) \
                or not indexer.can_read(p, path):
            return JSONResponse({"error": "not found"}, status_code=404)
        f = media.store.asset(id, path)
        if f is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(f, headers={"Cache-Control": "private, max-age=3600"})

    # ---------------- conversations ----------------

    @app.get("/api/conversations")
    def conversations(request: Request, mode: str | None = None):
        return chats.recent(owner=ctx.owner(request), mode=mode) if chats else []

    @app.get("/api/conversations/{cid}")
    def conversation(request: Request, cid: str):
        if not chats or not chats.exists(cid, ctx.owner(request)):
            return JSONResponse({"error": "not found"}, status_code=404)
        msgs = chats.messages(cid)
        if cfg.access_control:  # permissions may have changed since: hide sources no longer readable
            p = ctx.principal(request)
            for m in msgs:
                if m.get("sources"):
                    m["sources"] = [s for s in m["sources"] if s.get("web") or indexer.can_read(p, s.get("path", ""))]
        return msgs

    @app.delete("/api/conversations/{cid}")
    def delete_conversation(request: Request, cid: str):
        if chats and chats.exists(cid, ctx.owner(request)):
            chats.delete(cid)
        return {"deleted": True}

    # ---------------- chat ----------------

    @app.post("/api/chat")
    def chat(req: ChatRequest, request: Request):
        if req.web_query and not cfg.web_search:
            return JSONResponse({"error": "web search is turned off (web_search in config.yaml)"}, status_code=400)
        p = ctx.principal(request)
        owner = ctx.owner(request)
        filters = ctx.filters(p, req.filters.roots, req.filters.exts, req.filters.files)
        if req.filters.files and not filters.get("files"):
            return JSONResponse({"error": "the selected documents are no longer indexed"}, status_code=400)
        support = ctx.extras.get("support")
        if req.mode == "support" and support is None:
            return JSONResponse({"error": "support mode is not available"}, status_code=400)

        trace_id = uuid.uuid4().hex[:16]  # joins the answer, the query log and thumbs feedback

        def stream():
            t0 = time.time()
            cid, past = req.conversation_id, req.history
            if chats and cid and chats.exists(cid, owner, req.mode):
                past = chats.messages(cid)  # the saved conversation is the source of truth
            history = [{"role": m["role"], "content": str(m.get("content", ""))[:2000]}
                       for m in past[-cfg.history_turns * 2:]
                       if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
            steps, verification = [], None
            try:
                if chats:
                    if not (cid and chats.exists(cid, owner, req.mode)):
                        cid = chats.create(req.question, owner or "system", req.mode)
                    yield json.dumps({"type": "conversation", "id": cid}) + "\n"
                result = None
                events = (support.run(req.question, history, filters, p, cid) if req.mode == "support"
                          else pipeline.run(req.question, history, filters, req.web_query))
                for event in events:
                    if event["type"] == "_result":
                        result = event
                        continue
                    if event["type"] == "step":
                        steps.append(event)
                    elif event["type"] == "verification":
                        verification = event
                    yield json.dumps(event) + "\n"
                if chats:
                    chats.add(cid, "user", result.get("question_logged", req.question))
                    chats.add(cid, "assistant", result["answer"], {
                        "sources": result["sources"], "abstain": result["abstain"], "query": result["plan"]["query"],
                        "steps": steps, "verification": verification, "revised": result["revised"],
                        "trace_id": trace_id, **({"citations": result["citations"]} if result.get("citations") else {})})
                yield json.dumps({"type": "done", "llm_calls": result["llm_calls"],
                                  "ms": round((time.time() - t0) * 1000), "trace_id": trace_id}) + "\n"
                v = result["verification"] or {}
                ctx.log_query({"time": t0, "user": p.name, "mode": req.mode, "conversation": cid,
                               "trace_id": trace_id,
                               "question": result.get("question_logged", req.question),
                               "query": result["plan"]["query"],
                               "route": result["plan"]["route"], "sub_queries": result["plan"]["sub_queries"],
                               "grade": result["grade"], "best": result["best"], "abstain": result["abstain"],
                               "steps": steps, "llm_calls": result["llm_calls"], "total_ms": result["total_ms"],
                               "verified": bool(v), "unsupported": v.get("unsupported"), "checked": v.get("checked"),
                               "citation_errors": v.get("citation_errors"), "revised": result["revised"],
                               "web": bool(req.web_query), "hits": result["hits"],
                               "answer": result.get("answer_logged", result["answer"]),
                               "citations": {k: (result.get("citations") or {}).get(k)
                                             for k in ("recall", "precision", "uncited")},
                               **{k: result[k] for k in ("guard", "handoff") if k in result}})
                if cfg.access_control:
                    ctx.audit(request, "chat", ",".join(sorted({s.get("path", "") for s in result["sources"]}))[:500],
                              "ok", {"conversation": cid, "abstain": result["abstain"]})
            except Exception as e:
                log.exception("Chat failed")
                yield json.dumps({"type": "error", "text": str(e)}) + "\n"

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    # ---------------- modes ----------------
    from . import admin_api
    admin_api.install(app, ctx)
    ctx.extras.setdefault("modes", set()).update({"ask", "admin"} if auth is not None else {"ask"})
    for name in ("eval_api", "search_lab", "support", "sql_api", "code_api", "research_api"):
        try:
            module = __import__(f"rag.{name}", fromlist=["install"])
        except ImportError as e:  # a mode whose module is missing or whose optional package is absent
            if f"rag.{name}" not in str(e) and "No module named 'rag." not in str(e):
                log.warning("mode %s unavailable: %s", name, e)
            continue
        module.install(app, ctx)
    if cfg.api:  # last, so it is outermost: /v1 has its own authentication and never sees the UI's sessions
        from . import keys_api
        from .v1.app import install as install_v1
        install_v1(app, ctx, sorted(hosts))
        keys_api.install(app, ctx)
    return app


__all__ = ["create_app", "safe_name", "user_group"]
