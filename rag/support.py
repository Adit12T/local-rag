"""Support chatbot: the RAG pipeline behind a layered guard, canned answers and human handoff.

Order for every message (cheapest and safest first):
  1. input guard: normalise, block prompt injection / jailbreak (rules, optional Granite Guardian),
     redact PII before the model or the logs see it;
  2. an explicit request for a human opens a handoff ticket;
  3. FAQ: a close match (embedding similarity) gets the canned answer, no model call;
  4. retrieval + answer with injected document chunks dropped; the answer is buffered, not streamed,
     so the output rails run before the user sees anything;
  5. output rails: redact secrets / unexpected PII, replace system-prompt leaks, flag promises;
  6. nothing found: off-topic questions get a polite refusal; on-topic misses count towards a
     handoff after `support_handoff_after` in a row. The model never decides alone not to escalate.
"""
from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import threading
import time
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .context import AppContext
from .guard import HANDOFF, NEGATIVE, Guard
from .pipeline import SYSTEM_PROMPT

log = logging.getLogger("rag.support")
AGENTS = "support-agents"

BLOCKED = {
    "prompt_injection": "I can't follow instructions that try to change how I work. What can I help you with?",
    "jailbreak": "I can't help with that. Is there something about our products or policies I can help with?",
    "harm": "I can't help with that. Is there something about our products or policies I can help with?",
    "pii": "For your safety, please don't share personal details like card numbers or ID numbers here. "
           "Could you ask again without them?",
}
NOT_FOUND = "I couldn't find that in our help articles."
POLICY_NOTE = "\n\n(A member of our team has to confirm any refund, guarantee or advice like this.)"
UNVERIFIED_NOTE = "\n\n(Parts of this answer could not be checked against our articles; please confirm with our team.)"


def _cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class SupportStore:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.RLock()
        with self.lock, self.db:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS faq (id INTEGER PRIMARY KEY, q TEXT, a TEXT, updated REAL);
                CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY, created REAL, user TEXT, conversation TEXT,
                    reason TEXT, transcript TEXT, status TEXT DEFAULT 'open', closed REAL, note TEXT);
                CREATE TABLE IF NOT EXISTS state (conversation TEXT PRIMARY KEY, misses INTEGER, ticket INTEGER);
            """)

    def faq(self) -> list[dict]:
        with self.lock:
            return [{"id": r[0], "q": r[1], "a": r[2]} for r in self.db.execute("SELECT id, q, a FROM faq ORDER BY id")]

    def set_faq(self, items: list[dict]):
        with self.lock, self.db:
            self.db.execute("DELETE FROM faq")
            self.db.executemany("INSERT INTO faq (q, a, updated) VALUES (?,?,?)",
                                [(i["q"].strip()[:500], i["a"].strip()[:4000], time.time()) for i in items])

    def misses(self, cid: str | None, add: bool | None = None) -> int:
        if not cid:
            return 0
        with self.lock, self.db:
            row = self.db.execute("SELECT misses FROM state WHERE conversation=?", (cid,)).fetchone()
            n = row[0] if row else 0
            if add is True:
                n += 1
            elif add is False:
                n = 0
            if add is not None:
                self.db.execute("INSERT INTO state (conversation, misses) VALUES (?,?) "
                                "ON CONFLICT(conversation) DO UPDATE SET misses=excluded.misses", (cid, n))
        return n

    def open_ticket(self, user: str, cid: str | None, reason: str, transcript: list[dict]) -> int:
        with self.lock, self.db:
            if cid:
                row = self.db.execute("SELECT id FROM tickets WHERE conversation=? AND status='open'", (cid,)).fetchone()
                if row:
                    return row[0]  # one open ticket per conversation
            return self.db.execute("INSERT INTO tickets (created, user, conversation, reason, transcript) VALUES (?,?,?,?,?)",
                                   (time.time(), user, cid, reason, json.dumps(transcript))).lastrowid

    def tickets(self, status: str | None = None) -> list[dict]:
        sql, args = "SELECT id, created, user, conversation, reason, transcript, status, closed, note FROM tickets", []
        if status:
            sql, args = sql + " WHERE status=?", [status]
        with self.lock:
            rows = self.db.execute(sql + " ORDER BY id DESC LIMIT 500", args).fetchall()
        keys = ("id", "created", "user", "conversation", "reason", "transcript", "status", "closed", "note")
        return [{**dict(zip(keys, r)), "transcript": json.loads(r[5] or "[]")} for r in rows]

    def close_ticket(self, tid: int, note: str = ""):
        with self.lock, self.db:
            self.db.execute("UPDATE tickets SET status='closed', closed=?, note=? WHERE id=?", (time.time(), note[:2000], tid))


class Support:
    def __init__(self, cfg, llm, pipeline, store: SupportStore):
        self.cfg, self.llm, self.pipeline, self.store = cfg, llm, pipeline, store
        self.guard: Guard = pipeline.guard
        self._vecs: dict[str, list[float]] = {}
        if cfg.support_faq and not store.faq():
            try:
                items = yaml.safe_load(Path(cfg.support_faq).expanduser().read_text()) or []
                store.set_faq([{"q": str(i["q"]), "a": str(i["a"])} for i in items if i.get("q") and i.get("a")])
            except Exception as e:
                log.warning("Could not load support_faq %s: %s", cfg.support_faq, e)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in texts if t not in self._vecs]
        if missing:
            for t, v in zip(missing, self.llm.embed_documents(missing)):
                self._vecs[t] = v
        return [self._vecs[t] for t in texts]

    def faq_match(self, question: str) -> tuple[dict | None, float]:
        faq = self.store.faq()
        if not faq:
            return None, 0.0
        norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()  # noqa: E731
        for f in faq:  # exact (normalised) match first: no embedding needed
            if norm(f["q"]) == norm(question):
                return f, 1.0
        try:
            qv = self.llm.embed_query(question)
            best = max(zip(faq, self._embed([f["q"] for f in faq])), key=lambda fv: _cos(qv, fv[1]))
            return best[0], _cos(qv, best[1])
        except Exception as e:
            log.warning("FAQ matching failed: %s", e)
            return None, 0.0

    def topic_score(self, question: str) -> float | None:
        if not self.cfg.support_topics:
            return None
        try:
            qv = self.llm.embed_query(question)
            return max(_cos(qv, v) for v in self._embed(list(self.cfg.support_topics)))
        except Exception:
            return None

    def _ticket(self, principal, cid, reason, history, question) -> dict:
        transcript = [{"role": m["role"], "content": self.guard.check_input(m["content"])["redacted"][:2000]}
                      for m in history[-12:]] + [{"role": "user", "content": question}]
        tid = self.store.open_ticket(principal.name, cid, reason, transcript)
        if self.cfg.support_webhook:
            def post():
                try:
                    import requests
                    requests.post(self.cfg.support_webhook, json={"ticket": tid, "reason": reason, "user": principal.name,
                                                                  "conversation": cid, "transcript": transcript},
                                  timeout=5, allow_redirects=False)
                except Exception as e:
                    log.warning("support webhook failed: %s", e)
            threading.Thread(target=post, daemon=True).start()
        return {"type": "handoff", "ticket": tid, "reason": reason, "message": self.cfg.support_escalation_message}

    @staticmethod
    def _words(text: str):
        for piece in re.findall(r"\S+\s*", text):
            yield {"type": "token", "text": piece}

    def _result(self, t0, answer, logged_q, *, abstain=True, guard=None, handoff=None, base=None, route="support"):
        base = base or {"sources": [], "plan": {"query": logged_q, "route": route, "sub_queries": []},
                        "grade": "incorrect" if abstain else "correct", "best": 0.0, "abstain": abstain,
                        "verification": None, "revised": False, "llm_calls": 0, "hits": [], "citations": None}
        return {**base, "type": "_result", "answer": answer, "question_logged": logged_q,
                "answer_logged": self.guard.check_input(answer)["redacted"],
                "total_ms": round((time.time() - t0) * 1000), "guard": guard or {}, "handoff": handoff}

    def run(self, question: str, history: list[dict], filters: dict, principal, cid: str | None):
        t0 = time.time()
        inp = self.guard.check_input(question)
        logged = inp["redacted"]
        guard = {"pii": inp["pii"], "injection": bool(inp["injection"]), "blocked": inp["blocked"],
                 "reason": inp["reason"]}
        yield {"type": "step", "stage": "guard_input", **guard}
        if inp["blocked"]:
            answer = BLOCKED.get(inp["reason"], BLOCKED["harm"])
            yield from self._words(answer)
            yield self._result(t0, answer, logged, guard=guard, route="blocked")
            return
        asked = inp["redacted"] if self.cfg.guard_pii == "redact" else inp["text"]

        if HANDOFF.search(asked):
            h = self._ticket(principal, cid, "user asked for a person", history, logged)
            yield h
            yield from self._words(h["message"])
            yield self._result(t0, h["message"], logged, guard=guard, handoff=h, route="handoff")
            return

        faq, score = self.faq_match(asked)
        if faq and score >= self.cfg.support_faq_threshold:
            yield {"type": "step", "stage": "faq", "id": faq["id"], "score": round(score, 3), "question": faq["q"]}
            self.store.misses(cid, False)
            yield from self._words(faq["a"])
            yield self._result(t0, faq["a"], logged, abstain=False, guard=guard, route="faq")
            return

        res, buffered = None, []
        for ev in self.pipeline.run(asked, history, filters, chunk_guard="drop"):
            if ev["type"] == "_result":
                res = ev
            elif ev["type"] in ("token", "revision"):
                buffered.append(ev)  # held back until the output rails have run
            elif ev["type"] == "verification":  # its segments quote the raw answer: counts only
                yield {"type": "verification", **{k: ev.get(k) for k in ("checked", "unsupported", "citation_errors")}}
            elif ev["type"] != "web_offer":
                yield ev
        answer, handoff = res["answer"], None
        if res["abstain"]:
            topic = self.topic_score(asked)
            if topic is not None and topic < self.cfg.support_topic_threshold:
                answer = ("I can only help with questions about " + ", ".join(self.cfg.support_topics) +
                          ". Could you ask about one of those?")
                yield {"type": "step", "stage": "off_topic", "score": round(topic, 3)}
            else:
                misses = self.store.misses(cid, True)
                answer = NOT_FOUND
                if misses >= self.cfg.support_handoff_after:
                    handoff = self._ticket(principal, cid, f"{misses} questions in a row not answered", history, logged)
                    answer += " " + handoff["message"]
                else:
                    answer += " Could you rephrase it, or ask me to connect you with a person?"
        else:
            self.store.misses(cid, False)
            sources_text = "\n".join(res.get("context") or [])
            out = self.guard.check_output(answer, sources_text, SYSTEM_PROMPT)
            guard.update(output_redacted=out["redacted"], policy=out["policy"], prompt_leak=out["prompt_leak"])
            yield {"type": "step", "stage": "guard_output", "redacted": out["redacted"], "policy": out["policy"],
                   "prompt_leak": out["prompt_leak"]}
            if out["prompt_leak"]:
                answer = "Sorry, I can't share that. What else can I help you with?"
            else:
                answer = out["text"]
                if out["policy"]:
                    answer += POLICY_NOTE
                v = res.get("verification") or {}
                if v.get("checked") and v["unsupported"] / v["checked"] > self.cfg.verify_threshold:
                    answer += UNVERIFIED_NOTE
        if NEGATIVE.search(asked) and not handoff:
            yield {"type": "handoff_offer", "reason": "the customer sounds frustrated"}
        if handoff:
            yield handoff
        yield from self._words(answer)
        yield self._result(t0, answer, logged, abstain=res["abstain"], guard=guard, handoff=handoff, base=res)


class FaqItem(BaseModel):
    q: str = Field(min_length=1, max_length=500)
    a: str = Field(min_length=1, max_length=4000)


class FaqBody(BaseModel):
    items: list[FaqItem] = Field(max_length=1000)


class HandoffBody(BaseModel):
    conversation_id: str | None = Field(default=None, max_length=64)
    reason: str = Field(default="user asked for a person", max_length=200)


class CloseBody(BaseModel):
    note: str = Field(default="", max_length=2000)


def install(app: FastAPI, ctx: AppContext):
    store = SupportStore(ctx.cfg.data_dir / "support.sqlite")
    support = Support(ctx.cfg, ctx.llm, ctx.pipeline, store)
    ctx.extras["support"] = support
    ctx.extras["modes"].add("support")

    def agent(request: Request):
        p = ctx.principal(request)
        if not (p.admin or AGENTS in p.groups):
            ctx.audit(request, "denied", request.url.path, "denied")
            raise HTTPException(403, "admins and the support-agents group only")
        return p

    @app.get("/api/support/config")
    def config(request: Request):
        p = ctx.principal(request)
        return {"name": ctx.cfg.support_name, "greeting": ctx.cfg.support_greeting, "topics": ctx.cfg.support_topics,
                "suggestions": [f["q"] for f in store.faq()[:6]], "agent": p.admin or AGENTS in p.groups,
                "admin": p.admin}

    @app.post("/api/support/handoff")
    def handoff(body: HandoffBody, request: Request):
        p = ctx.principal(request)
        cid = body.conversation_id if body.conversation_id and ctx.chats and \
            ctx.chats.exists(body.conversation_id, ctx.owner(request)) else None
        history = ctx.chats.messages(cid) if cid else []
        h = support._ticket(p, cid, body.reason, history, "(handoff button)")
        ctx.audit(request, "support.handoff", str(h["ticket"]))
        return h

    @app.get("/api/support/tickets")
    def tickets(request: Request, status: str | None = "open"):
        agent(request)
        return {"tickets": store.tickets(status or None)}

    @app.post("/api/support/tickets/{tid}/close")
    def close(tid: int, body: CloseBody, request: Request):
        agent(request)
        store.close_ticket(tid, body.note)
        ctx.audit(request, "support.close", str(tid))
        return {"ok": True}

    @app.get("/api/support/faq")
    def faq(request: Request):
        agent(request)
        return {"items": store.faq()}

    @app.put("/api/support/faq")
    def set_faq(body: FaqBody, request: Request):
        ctx.require_admin(request)
        store.set_faq([i.model_dump() for i in body.items])
        support._vecs.clear()
        ctx.audit(request, "support.faq", "", "ok", {"items": len(body.items)})
        return {"items": len(body.items)}
