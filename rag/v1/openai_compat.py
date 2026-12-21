"""OpenAI-compatible endpoints, so existing chat apps and SDKs can use the documents unchanged.

The model name picks the documents: `local-rag` (all the key may read) or `local-rag/<collection id>`.
Citations come back as [n] in the text, as `annotations` (url_citation) and, complete, in `citations`.
"""
from __future__ import annotations

import base64
import json
import re
import struct
import time

from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..ollama_client import OllamaError
from . import models as M
from .engine import Ask
from .problems import ApiError

BASE = "local-rag"
_MARK = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out = []
    for part in content:
        if part.get("type") not in ("text", "input_text") or not isinstance(part.get("text"), str):
            raise ApiError(400, "invalid_request", "Only text content is supported.")
        out.append(part["text"])
    return "\n".join(out)


def annotations(answer: str, sources: list[dict], base: str) -> list[dict]:
    by_n, out = {s["n"]: s for s in sources}, []
    for m in _MARK.finditer(answer):
        for n in (int(x) for x in m.group(1).split(",")):
            if n in by_n:
                out.append({"type": "url_citation", "url_citation": {
                    "url": f"{base}/documents/{by_n[n]['document_id']}", "title": by_n[n]["name"],
                    "start_index": m.start(), "end_index": m.end()}})
    return out


def install(app, api, need, errors):
    cfg, llm = api.ctx.cfg, api.ctx.llm

    @app.get("/models", response_model=dict, tags=["OpenAI-compatible"])
    def models(key=need("query")):
        names = [BASE] + [f"{BASE}/{c['id']}" for c in api.collections.visible(key.principal)]
        return {"object": "list", "data": [{"id": n, "object": "model", "created": 0, "owned_by": "local-rag"} for n in names]}

    @app.post("/chat/completions", response_model=dict, tags=["OpenAI-compatible"], responses={
        200: {"content": {"text/event-stream": {}}}, 502: errors[503], 504: errors[503]})
    def chat(body: M.ChatBody, request: Request, key=need("query")):
        """Chat completions answered from the documents. System messages are ignored: they must not
        override the rule that answers come from the sources."""
        if body.tools or (body.n or 1) != 1:
            raise ApiError(400, "invalid_request", "tools and n > 1 are not supported.")
        base, _, collection = body.model.partition("/")
        if base != BASE:
            raise ApiError(404, "not_found", f"The model {body.model[:100]!r} does not exist; use {BASE!r} (see /v1/models).")
        turns = [{"role": m.role, "content": _text(m.content)} for m in body.messages if m.role in ("user", "assistant")]
        if not turns or turns[-1]["role"] != "user" or not turns[-1]["content"].strip():
            raise ApiError(400, "invalid_request", "The last message must be a user message with text.")
        question = turns.pop()["content"].strip()
        if len(question) > 4000:
            raise ApiError(400, "invalid_request", "The question may have at most 4000 characters.")
        history = [{**t, "content": t["content"][:2000]} for t in turns[-cfg.history_turns * 2:] if t["content"].strip()]
        run = api.engine.start(Ask(question, history, [collection] if collection else [],
                                   max_tokens=body.max_completion_tokens or body.max_tokens, temperature=body.temperature),
                               key, request.state.request_id, request.state.rec)
        base_url = f"{request.url.scheme}://{request.headers.get('host', 'localhost')}/v1"
        head = {"id": f"chatcmpl-{run.id[4:]}", "created": int(time.time()), "model": body.model}

        def usage(r):
            i, o = r["usage"]["input_tokens"], r["usage"]["output_tokens"]
            return {"prompt_tokens": i, "completion_tokens": o, "total_tokens": i + o}

        if not body.stream:
            r = run.result()
            return JSONResponse({**head, "object": "chat.completion", "usage": usage(r), "choices": [{
                "index": 0, "finish_reason": r["finish_reason"], "logprobs": None,
                "message": {"role": "assistant", "content": r["answer"], "refusal": None,
                            "annotations": annotations(r["answer"], r["sources"], base_url)}}],
                "citations": r["citations"], "sources": [M.Source(**s).model_dump() for s in r["sources"]]})

        def chunk(delta: dict, finish=None, **more):
            return "data: " + json.dumps({**head, "object": "chat.completion.chunk", **more, "choices": [
                {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}) + "\n\n"

        # This protocol cannot take text back. When answers are checked (and maybe corrected) after they are
        # written, hold the text until the check is done instead of showing something that is then withdrawn.
        hold = api.ctx.pipeline.verifier is not None

        async def stream():
            from .app import follow
            yield chunk({"role": "assistant", "content": ""})
            sent = ""
            async for ev in follow(run, request):
                if ev is None:
                    yield ": keep-alive\n\n"
                elif ev["type"] == "delta" and not hold:
                    sent += ev["text"]
                    yield chunk({"content": ev["text"]})
                elif ev["type"] == "error":
                    yield "data: " + json.dumps({"error": ev["error"].body(run.id)["error"]}) + "\n\n"
                    return
                elif ev["type"] == "done":
                    r = ev["response"]
                    if r["answer"].strip() != sent.strip():
                        yield chunk({"content": ("\n\n" if sent else "") + r["answer"]})
                    yield chunk({"annotations": annotations(r["answer"], r["sources"], base_url)}, r["finish_reason"],
                                citations=r["citations"])
                    if (body.stream_options or {}).get("include_usage"):
                        yield "data: " + json.dumps({**head, "object": "chat.completion.chunk", "choices": [],
                                                     "usage": usage(r)}) + "\n\n"
                    yield "data: [DONE]\n\n"
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/embeddings", response_model=dict, tags=["OpenAI-compatible"])
    def embeddings(body: M.EmbeddingBody, request: Request, key=need("embeddings")):
        """Embeddings from the server's own embedding model (whatever `model` says)."""
        texts = [body.input] if isinstance(body.input, str) else body.input
        if not 1 <= len(texts) <= 64 or any(not t.strip() or len(t) > 8000 for t in texts):
            raise ApiError(400, "invalid_request", "Send 1 to 64 non-empty texts of at most 8000 characters.")
        api.limiter.quota(key)
        with api.limiter.concurrent(key):
            try:
                vectors = llm.embed_documents(texts)
            except OllamaError:
                raise ApiError(503, "model_unavailable", "The embedding model cannot be reached right now.",
                               {"Retry-After": "15"}) from None

        def shape(v):
            return base64.b64encode(struct.pack(f"<{len(v)}f", *v)).decode() if body.encoding_format == "base64" else v
        n = sum(map(len, texts)) // 4  # estimate
        api.db.run("INSERT INTO usage (id, ts, key_id, owner, input) VALUES (?,?,?,?,?)", request.state.request_id,
                   time.time(), key.id, key.owner, n)
        api.metrics.tokens.labels("input").inc(n)
        return {"object": "list", "model": getattr(llm, "embed_model", "") or "embedding",
                "data": [{"object": "embedding", "index": i, "embedding": shape(v)} for i, v in enumerate(vectors)],
                "usage": {"prompt_tokens": n, "total_tokens": n}}
