"""Runs one question for the API: queue slot, limits, cache, deadline, cancellation, and a clean event stream.

Events: meta -> sources -> delta... -> [replace] -> citations -> done | error
  `replace` carries a corrected full answer (the checker removed unsupported statements): show it instead.
"""
from __future__ import annotations

import collections
import hashlib
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field

from ..ollama_client import ModelUnavailable, OllamaError
from ..resilience import OPTIONS, USAGE, Usage
from .collections import doc_id
from .problems import ApiError

log = logging.getLogger("rag.api")
CACHE_VERSION = 1


@dataclass
class Ask:
    question: str
    history: list[dict] = field(default_factory=list)
    collections: list[str] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    mode: str = "ask"
    max_tokens: int | None = None
    temperature: float | None = None
    contexts: bool = False
    cache: bool = True
    allow_degraded: bool = False


class AnswerCache:
    """Exact matches only. (A cache that answers *similar* questions can be poisoned and can cross access
    limits.) The key holds what the caller may read and the state of the index, so a change to either misses."""

    def __init__(self, ttl: float, size: int = 500):
        self.ttl, self.size = ttl, size
        self.items: collections.OrderedDict[str, tuple[float, dict]] = collections.OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self.lock:
            found = self.items.get(key)
            if not found or found[0] < time.monotonic():
                self.items.pop(key, None)
                return None
            self.items.move_to_end(key)
            return found[1]

    def put(self, key: str, value: dict):
        with self.lock:
            self.items[key] = (time.monotonic() + self.ttl, value)
            while len(self.items) > self.size:
                self.items.popitem(last=False)


class Engine:
    def __init__(self, ctx, db, limiter, gate, cols, metrics):
        self.ctx, self.db, self.limiter, self.gate, self.cols, self.metrics = ctx, db, limiter, gate, cols, metrics
        self.cfg = ctx.cfg
        self.cache = AnswerCache(self.cfg.api_cache_ttl_s)

    # ---------- what the caller sees ----------

    def filters(self, key, collection_ids: list[str], document_ids: list[str]) -> dict:
        roots = self.cols.roots(collection_ids, key.principal)
        files = [self.cols.document(d, key.principal)[1] for d in document_ids]
        return self.ctx.filters(key.principal, roots, None, files)

    def source(self, s: dict, text: str | None = None) -> dict:
        """A source without server paths."""
        path = s.get("path", s.get("source", ""))
        out = {k: v for k, v in s.items() if k in ("n", "name", "heading", "page", "score", "line_start", "line_end",
                                                    "start_line", "end_line", "lines")}
        out.update(document_id=doc_id(path), collection_id=self.cols.id_of(path))
        if text is not None:
            out["text"] = text
        return out

    def _citation(self, c: dict) -> dict:
        out = {k: c[k] for k in ("n", "status", "quote", "score", "page") if k in c}
        if c.get("path"):
            out.update(document_id=doc_id(c["path"]), document=c.get("name", ""))
        return out

    def search(self, query: str, filters: dict, **kw) -> dict:
        """Hybrid search; keywords only when the embedding model is down."""
        f = {k: v for k, v in filters.items() if v is not None}
        try:
            return {**self.ctx.indexer.search(query, **kw, **f), "degraded": False}
        except ModelUnavailable:
            if kw.pop("mode", None) == "dense":
                raise
            return {**self.ctx.indexer.search(query, mode="keyword", **kw, **f), "degraded": True}

    # ---------- cache ----------

    def _cache_key(self, ask: Ask, filters: dict) -> str | None:
        if not ask.cache or self.cfg.api_cache_ttl_s <= 0 or ask.mode != "ask":
            return None
        llm = self.ctx.llm
        parts = [CACHE_VERSION, self.ctx.indexer.generation, filters.get("acl"), filters.get("roots"), filters.get("files"),
                 " ".join(ask.question.split()), ask.history, ask.max_tokens, ask.temperature, ask.contexts,
                 getattr(llm, "chat_model", ""), getattr(llm, "signature", "")]
        return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()

    # ---------- run ----------

    def start(self, ask: Ask, key, request_id: str, rec: dict) -> "Run":
        """Checks limits and waits for a slot *before* returning, so refusals are real 429/503 responses."""
        filters = self.filters(key, ask.collections, ask.documents)
        run = Run(self, ask, key, request_id, rec, filters)
        ckey = self._cache_key(ask, filters)
        if ckey:
            hit = self.cache.get(ckey)
            self.metrics.cache.labels("hit" if hit else "miss").inc()
            if hit:
                run.replay(hit)
                return run
        run.cache_key = ckey
        self.limiter.quota(key)
        held = self.limiter.concurrent(key)
        held.__enter__()
        try:
            self.gate.acquire()
        except ApiError:
            held.__exit__(None, None, None)
            if ask.allow_degraded:
                run.degrade()
                return run
            raise
        run.held = held
        # The worker owns the slot and always gives it back, even if the client has already gone.
        threading.Thread(target=run.work, daemon=True, name="rag-answer").start()
        return run


class Run:
    def __init__(self, engine: Engine, ask: Ask, key, request_id: str, rec: dict, filters: dict):
        self.e, self.ask, self.key, self.id, self.rec, self.filters = engine, ask, key, request_id, rec, filters
        self.q: queue.Queue = queue.Queue()
        self.cancelled = threading.Event()
        self.cache_key: str | None = None
        self.held = None
        self.t0 = time.time()

    # ---------- consumer side ----------

    def next(self, timeout: float) -> dict | None:
        """The next event, or None when nothing came in time."""
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def result(self) -> dict:
        """Wait for the end (non-streaming). Raises ApiError when the answer failed."""
        while True:
            ev = self.q.get()
            if ev["type"] == "error":
                raise ev["error"]
            if ev["type"] == "done":
                return ev["response"]

    def put(self, type_: str, **data):
        self.q.put({"type": type_, **data})

    # ---------- producer side ----------

    def _meta(self, cached=False, degraded=False):
        self.put("meta", data={"request_id": self.id, "model": getattr(self.e.ctx.llm, "chat_model", ""),
                               "mode": self.ask.mode, "cached": cached, "degraded": degraded})

    def replay(self, hit: dict):
        response = {**hit, "request_id": self.id, "cached": True, "usage": {**hit["usage"], "input_tokens": 0,
                                                                         "output_tokens": 0}}
        self.rec["cached"] = 1
        self._meta(cached=True)
        self.put("sources", data=response["sources"])
        self.put("delta", text=response["answer"])
        self.put("citations", data=response["citations"])
        self._log(response, None)
        self.put("done", response=response)

    def _failure(self, e: Exception) -> ApiError:
        if isinstance(e, ApiError):
            return e
        if isinstance(e, ModelUnavailable):
            return ApiError(503, "model_unavailable", "The language model cannot be reached right now.", {"Retry-After": "15"})
        if isinstance(e, OllamaError):
            return ApiError(502, "model_error", "The language model returned an error.")
        return ApiError(500, "internal", "Something went wrong while answering.")

    def work(self):
        usage = Usage()
        USAGE.set(usage)
        limit = min(self.ask.max_tokens or self.e.cfg.api_max_output_tokens, self.e.cfg.api_max_output_tokens)
        OPTIONS.set({"max_tokens": limit, "temperature": self.ask.temperature})
        m, final, ended = self.e.metrics, None, False
        try:
            final = self._answer(usage)
        except Exception as e:
            problem = self._failure(e)
            if not isinstance(e, ApiError):
                log.warning("%s failed: %s: %s", self.id, type(e).__name__, e, exc_info=problem.status == 500)
            if isinstance(e, ModelUnavailable) and self.ask.allow_degraded:
                ended = True
            else:
                m.answers.labels("error").inc()
                final = {"type": "error", "error": problem}
        finally:
            inp, out = usage.input, usage.output
            m.tokens.labels("input").inc(inp)
            m.tokens.labels("output").inc(out)
            try:
                self.e.db.run("INSERT INTO usage (id, ts, key_id, owner, input, output) VALUES (?,?,?,?,?,?)"
                              " ON CONFLICT(id) DO UPDATE SET input=excluded.input, output=excluded.output",
                              self.id, self.t0, self.key.id, self.key.owner, inp, out)
            finally:
                self.held.__exit__(None, None, None)
                self.e.gate.release()
        if ended:
            self.degrade()
        elif final:
            self.q.put(final)

    def _events(self):
        ask, ctx = self.ask, self.e.ctx
        if ask.mode == "support":
            support = ctx.extras.get("support")
            if support is None:
                raise ApiError(400, "invalid_request", "Support mode is not available on this server.")
            return support.run(ask.question, ask.history, self.filters, self.key.principal, None)
        return ctx.pipeline.run(ask.question, ask.history, self.filters)

    def _answer(self, usage: Usage) -> dict | None:
        m, cfg = self.e.metrics, self.e.cfg
        deadline = self.t0 + cfg.api_request_timeout_s
        self._meta()
        events, res, first, mark = self._events(), None, None, time.time()
        try:
            for ev in events:
                if self.cancelled.is_set():
                    m.answers.labels("cancelled").inc()
                    return None
                if time.time() > deadline:
                    raise ApiError(504, "timeout", f"No complete answer within {cfg.api_request_timeout_s:g} seconds.")
                kind = ev["type"]
                if kind == "sources":
                    if first is None:
                        m.stage.labels("retrieve").observe(time.time() - mark)
                        mark = time.time()
                    # when nothing relevant was found, the "closest matches" are not sources of the answer
                    self.put("sources", data=[] if ev.get("abstain") else [self.e.source(s) for s in ev["sources"]])
                elif kind == "token":
                    if first is None:
                        first = time.time()
                        m.first_token.observe(first - self.t0)
                    self.put("delta", text=ev["text"])
                elif kind == "revision":
                    self.put("replace", text=ev["text"])
                elif kind == "step" and ev.get("stage") == "verify":
                    m.stage.labels("generate").observe(time.time() - mark)
                    mark = time.time()
                elif kind == "_result":
                    res = ev
        finally:
            events.close()  # stops the model call when we leave early
        m.stage.labels("finish").observe(time.time() - mark)
        return {"type": "done", "response": self._finish(res, usage)}

    def _finish(self, res: dict, usage: Usage) -> dict:
        m, abstain = self.e.metrics, bool(res.get("abstain"))
        cites = [self.e._citation(c) for c in (res.get("citations") or {}).get("items", [])]
        texts = res.get("context") or []
        raw = [] if abstain else res.get("sources") or []
        sources = [self.e.source(s, texts[i] if self.ask.contexts and i < len(texts) else None) for i, s in enumerate(raw)]
        if not usage.exact and not abstain:  # a model server that reports no counts: about 4 characters per token
            usage.input = (sum(map(len, texts)) + len(self.ask.question)) // 4
            usage.output = len(res["answer"]) // 4
        v = res.get("verification") or {}
        blocked = bool((res.get("guard") or {}).get("blocked"))
        response = {
            "request_id": self.id, "answer": res["answer"], "found": not abstain, "sources": sources, "citations": cites,
            "verification": {"checked": v.get("checked", 0), "unsupported": v.get("unsupported", 0)} if v else None,
            "usage": {"input_tokens": usage.input, "output_tokens": usage.output, "estimated": not usage.exact},
            "finish_reason": usage.finish, "cached": False, "degraded": False}
        self.put("citations", data=cites)
        m.answers.labels("blocked" if blocked else "not_found" if abstain else "answered").inc()
        for c in cites:
            m.citations.labels(c["status"]).inc()
        if res.get("best") is not None:
            m.score.observe(max(0.0, min(1.0, float(res["best"]))))
        if self.cache_key and not v.get("unsupported") and usage.finish == "stop" \
                and all(c["status"] in ("verified", "weak") for c in cites):
            self.e.cache.put(self.cache_key, response)
        self._log(response, res)
        return response

    def degrade(self):
        """No model: return the best matching passages instead of a written answer."""
        self._meta(degraded=True)
        try:
            found = self.e.search(self.ask.question, self.filters, k=3)
        except Exception as e:
            log.warning("%s degraded search failed: %s", self.id, e)
            self.q.put({"type": "error", "error": self._failure(e)})
            return
        hits = [] if found["grade"] == "incorrect" else found["hits"]
        sources = [self.e.source({**h, "n": i, "path": h["source"]}, h["text"][:1200]) for i, h in enumerate(hits, 1)]
        answer = ("The language model is not available right now. These passages match your question:\n\n" +
                  "\n\n".join(f"{s['name']}: {s['text'][:400]} [{s['n']}]" for s in sources)) if hits else (
            "The language model is not available right now, and no passage clearly matches your question.")
        response = {"request_id": self.id, "answer": answer, "found": bool(hits), "sources": sources, "citations": [],
                    "verification": None, "usage": {"input_tokens": 0, "output_tokens": 0, "estimated": False},
                    "finish_reason": "stop", "cached": False, "degraded": True}
        self.e.metrics.answers.labels("degraded").inc()
        self.put("sources", data=sources)
        self.put("replace", text=answer)
        self.put("citations", data=[])
        self._log(response, None)
        self.put("done", response=response)

    def _log(self, response: dict, res: dict | None):
        """Same query log as the UI, so API answers show up in the Eval tab's live metrics."""
        res = res or {}
        plan, v = res.get("plan") or {}, res.get("verification") or {}
        self.e.ctx.log_query({
            "time": self.t0, "user": self.key.owner, "mode": f"api:{self.ask.mode}", "key": self.key.id,
            "trace_id": self.id, "question": res.get("question_logged", self.ask.question if self.ask.mode == "ask" else ""),
            "query": plan.get("query"), "route": plan.get("route"), "grade": res.get("grade"), "best": res.get("best"),
            "abstain": not response["found"], "llm_calls": res.get("llm_calls", 0),
            "total_ms": round((time.time() - self.t0) * 1000), "verified": bool(v), "unsupported": v.get("unsupported"),
            "checked": v.get("checked"), "citation_errors": v.get("citation_errors"), "revised": res.get("revised"),
            "hits": res.get("hits", []), "answer": res.get("answer_logged", response["answer"]),
            "cached": response["cached"], "degraded": response["degraded"]})
        if self.e.cfg.access_control and self.e.ctx.auth is not None:
            self.e.ctx.auth.audit(self.key.owner, "api.query", ",".join(s["document_id"] for s in response["sources"])[:500],
                                  "ok", {"key": self.key.id, "request": self.id})
