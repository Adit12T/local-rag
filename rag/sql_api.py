"""Data tab API: chat with databases, CSV files and the tables found in your documents.

Sources come from `databases:` in config.yaml (connection strings never reach the model or the UI;
prefer url_env so the secret stays in the environment). With access control on, a database is
available only to admins and the groups listed for it. The built-in "documents" source holds the
tables extracted from documents the current user may read, rebuilt per set of readable tables.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .context import AppContext
from .sql import DuckSource, ExampleStore, SqlRefused, ask, chart_for, open_source, validate

log = logging.getLogger("rag.sql")
DOCS = "documents"


class AskBody(BaseModel):
    source: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=2000)
    history: list[dict] = Field(default_factory=list, max_length=50)
    conversation_id: str | None = Field(default=None, max_length=64)


class RunBody(BaseModel):
    source: str = Field(min_length=1, max_length=80)
    sql: str = Field(min_length=1, max_length=20000)


class ExampleBody(BaseModel):
    source: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=1000)
    sql: str = Field(min_length=1, max_length=5000)


def install(app: FastAPI, ctx: AppContext):
    cfg = ctx.cfg
    specs = {s["name"]: s for s in (cfg.databases or []) if isinstance(s, dict) and s.get("name")}
    opened: dict[str, object] = {}
    errors: dict[str, str] = {}
    lock = threading.Lock()
    doc_cache: OrderedDict = OrderedDict()
    examples = ExampleStore(cfg.data_dir / "sql.sqlite")
    media = ctx.indexer.media
    ctx.extras["modes"].add("data")
    llm = ctx.llm
    if cfg.sql_model and hasattr(llm, "chat_model"):
        llm = copy.copy(ctx.llm)
        llm.chat_model = cfg.sql_model

    def may_use(p, name: str) -> bool:
        if name == DOCS:
            return media is not None
        spec = specs.get(name)
        if spec is None:
            return False
        if not cfg.access_control or p.admin:
            return True
        return bool(set(spec.get("groups") or []) & set(p.all_groups))  # no groups listed = admins only

    def doc_tables(p) -> list[dict]:
        readable = {d["path"] for d in ctx.indexer.documents(p if cfg.access_control else None)}
        return [t for t in media.store.tables(readable)] if media else []

    def source(p, name: str):
        if not may_use(p, name):
            raise HTTPException(404, "no such data source")
        if name == DOCS:
            tables = doc_tables(p)
            key = hashlib.sha1(json.dumps(sorted(t["id"] for t in tables)).encode()).hexdigest()
            with lock:
                if key not in doc_cache:
                    doc_cache[key] = DuckSource({"name": DOCS, "timeout_s": cfg.sql_timeout_s}, tables=tables)
                    while len(doc_cache) > 8:
                        doc_cache.popitem(last=False)
                doc_cache.move_to_end(key)
                return doc_cache[key]
        with lock:
            if name not in opened:
                try:
                    spec = {"timeout_s": cfg.sql_timeout_s, **specs[name]}
                    opened[name] = open_source(spec)
                    errors.pop(name, None)
                except Exception as e:
                    errors[name] = str(e)[:300]
                    log.warning("data source %s could not be opened: %s", name, e)
                    raise HTTPException(503, f"data source {name} is not available: {errors[name]}") from None
            return opened[name]

    @app.get("/api/data/sources")
    def sources(request: Request):
        p = ctx.principal(request)
        out = []
        for name, spec in specs.items():
            if may_use(p, name):
                kind = "csv" if spec.get("csv") else (spec.get("url") or spec.get("url_env") or "").split(":", 1)[0]
                out.append({"name": name, "kind": kind or "env", "description": spec.get("description", ""),
                            "error": errors.get(name)})
        if media is not None:
            n = len(doc_tables(p))
            out.append({"name": DOCS, "kind": "duckdb", "description": f"{n} tables found in your documents",
                        "tables": n})
        return {"sources": out, "model": getattr(llm, "chat_model", cfg.chat_model)}

    @app.get("/api/data/schema")
    def schema(request: Request, name: str):
        s = source(ctx.principal(request), name)
        return {"name": s.name, "dialect": s.dialect, "tables": s.tables()}

    @app.post("/api/data/run")
    def run_sql(body: RunBody, request: Request):
        p = ctx.principal(request)
        s = source(p, body.source)
        try:
            safe = validate(body.sql, s.dialect, {t["name"] for t in s.tables()}, s.hidden_map(), cfg.sql_row_limit)
        except SqlRefused as e:
            ctx.audit(request, "sql.refused", body.source, "denied", {"sql": body.sql[:500]})
            raise HTTPException(400, str(e)) from None
        try:
            cols, rows = s.run(safe, cfg.sql_row_limit)
        except Exception as e:
            raise HTTPException(400, f"database error: {str(e).splitlines()[0][:300]}") from None
        ctx.audit(request, "sql.run", body.source, "ok", {"sql": safe[:500], "rows": len(rows)})
        return {"sql": safe, "columns": cols, "rows": rows[:500], "total": len(rows),
                "truncated": len(rows) >= cfg.sql_row_limit, "chart": chart_for(cols, rows)}

    @app.post("/api/data/ask")
    def ask_route(body: AskBody, request: Request):
        p = ctx.principal(request)
        s = source(p, body.source)
        owner, chats = ctx.owner(request), ctx.chats
        trace_id = uuid.uuid4().hex[:16]

        def stream():
            t0, cid, result, sqls = time.time(), body.conversation_id, None, []
            history = body.history
            if chats and cid and chats.exists(cid, owner, "data"):
                history = chats.messages(cid)
            history = [{"role": m["role"], "content": str(m.get("content", ""))[:1000]} for m in history[-8:]
                        if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
            try:
                if chats:
                    if not (cid and chats.exists(cid, owner, "data")):
                        cid = chats.create(body.question, owner or "system", "data")
                    yield json.dumps({"type": "conversation", "id": cid}) + "\n"
                for ev in ask(s, llm, body.question, history, examples, cfg.sql_retries, cfg.sql_row_limit):
                    if ev["type"] == "_result":
                        result = ev
                        continue
                    if ev["type"] == "sql":
                        sqls.append(ev)
                    yield json.dumps(ev, default=str) + "\n"
                if chats:
                    chats.add(cid, "user", body.question)
                    chats.add(cid, "assistant", result["answer"], {"sql": result["sql"], "source": body.source,
                                                                   "columns": result["columns"],
                                                                   "rows": result["rows"][:50], "trace_id": trace_id})
                yield json.dumps({"type": "done", "llm_calls": result["llm_calls"], "trace_id": trace_id,
                                  "ms": round((time.time() - t0) * 1000)}) + "\n"
                ctx.log_query({"time": t0, "user": p.name, "mode": "data", "source": body.source, "trace_id": trace_id,
                               "conversation": cid, "question": body.question, "sql": result["sql"],
                               "ok": result["ok"], "attempts": len(sqls), "rows": len(result["rows"]),
                               "abstain": not result["ok"], "llm_calls": result["llm_calls"],
                               "total_ms": result["total_ms"], "answer": result["answer"]})
                ctx.audit(request, "sql.ask", body.source, "ok" if result["ok"] else "failed",
                          {"sql": (result["sql"] or "")[:500], "attempts": len(sqls)})
            except Exception as e:
                log.exception("data question failed")
                yield json.dumps({"type": "error", "text": str(e)[:300]}) + "\n"

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    @app.post("/api/data/examples")
    def add_example(body: ExampleBody, request: Request):
        p = ctx.principal(request)
        s = source(p, body.source)
        try:
            safe = validate(body.sql, s.dialect, {t["name"] for t in s.tables()}, s.hidden_map(), cfg.sql_row_limit)
        except SqlRefused as e:
            raise HTTPException(400, str(e)) from None
        examples.add(body.source, body.question, safe, p.name)
        return {"ok": True}

    @app.get("/api/data/examples")
    def list_examples(request: Request, source: str):
        p = ctx.principal(request)
        if not may_use(p, source):
            raise HTTPException(404, "no such data source")
        return {"examples": examples.list(source)}

    @app.delete("/api/data/examples/{eid}")
    def delete_example(eid: int, request: Request):
        if cfg.access_control:
            ctx.require_admin(request)
        examples.delete(eid)
        return {"ok": True}
