"""Research tab API: plan -> approve -> research -> cited report, as a resumable background job."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field

from .context import AppContext
from .research import Researcher, ResearchStore, report_docx

CAPS = {"searches": 60, "passages": 80, "llm_calls": 150, "seconds": 3600}


class StartBody(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    web: bool = False
    roots: list[str] = Field(default_factory=list, max_length=20)
    files: list[str] = Field(default_factory=list, max_length=50)
    auto_approve: bool = False
    budget: dict = Field(default_factory=dict)


class ApproveBody(BaseModel):
    plan: dict | None = None


def install(app: FastAPI, ctx: AppContext):
    store = ResearchStore(ctx.cfg.data_dir / "research.sqlite")
    r = Researcher(ctx, store)
    ctx.extras["research"] = r
    ctx.extras["modes"].add("research")
    for job in store.list(None):  # jobs cut off by a restart can be resumed
        if job["status"] in ("running", "planning"):
            store.update(job["id"], status="interrupted")

    def own(request: Request, jid: str) -> dict:
        job = store.get(jid)
        p = ctx.principal(request)
        if job is None or (job["owner"] != p.name and not p.admin):
            raise HTTPException(404, "no such research job")
        return job

    @app.post("/api/research")
    def start(body: StartBody, request: Request):
        p = ctx.principal(request)
        if body.web and not ctx.cfg.web_search:
            raise HTTPException(400, "web search is turned off (web_search in config.yaml)")
        budget = {k: max(1, min(int(v), CAPS[k])) for k, v in body.budget.items() if k in CAPS}
        f = ctx.filters(p, body.roots, None, body.files)
        options = {"web": body.web, "roots": f["roots"], "files": f.get("files"), "auto_approve": body.auto_approve,
                   "budget": budget}
        jid = store.create(p.name, body.question.strip(), options)
        ctx.audit(request, "research.start", jid, "ok", {"web": body.web})
        r.start(jid, p.name)
        return {"id": jid}

    @app.get("/api/research")
    def jobs(request: Request):
        p = ctx.principal(request)
        return {"jobs": store.list(None if (p.admin and ctx.cfg.access_control is False) else p.name)}

    @app.get("/api/research/{jid}")
    def job(jid: str, request: Request, after: int = 0):
        j = own(request, jid)
        return {"job": {k: j[k] for k in ("id", "question", "status", "options", "plan", "used", "error", "report",
                                         "created", "updated")} | {"cards": len(j["cards"] or [])},
                "events": store.events(jid, after), "running": jid in r.running}

    @app.post("/api/research/{jid}/approve")
    def approve(jid: str, body: ApproveBody, request: Request):
        j = own(request, jid)
        if j["status"] != "awaiting_approval":
            raise HTTPException(409, f"the job is {j['status']}, not waiting for approval")
        plan = r.clean_plan(body.plan) if body.plan else j["plan"]
        if not plan["sections"]:
            raise HTTPException(400, "the plan needs at least one section with a query")
        store.update(jid, plan=plan, status="running")
        store.emit(jid, {"type": "plan", "plan": plan, "approved": True})
        r.start(jid, j["owner"])
        return {"ok": True}

    @app.post("/api/research/{jid}/cancel")
    def cancel(jid: str, request: Request):
        own(request, jid)
        if jid in r.running:
            r.running[jid].set()
        else:
            store.update(jid, status="cancelled")
        return {"ok": True}

    @app.post("/api/research/{jid}/resume")
    def resume(jid: str, request: Request):
        j = own(request, jid)
        if j["status"] not in ("interrupted", "cancelled", "failed") or jid in r.running:
            raise HTTPException(409, f"the job is {j['status']}")
        if j["plan"] is None:
            store.update(jid, status="planning")
        else:
            store.update(jid, status="running")
        r.start(jid, j["owner"])
        return {"ok": True}

    @app.get("/api/research/{jid}/export")
    def export(jid: str, request: Request, format: str = "md"):
        j = own(request, jid)
        if not j["report"]:
            raise HTTPException(409, "the report is not ready")
        name = "research-report"
        if format == "docx":
            return Response(report_docx(j["report"]),
                            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            headers={"Content-Disposition": f'attachment; filename="{name}.docx"'})
        return PlainTextResponse(j["report"], media_type="text/markdown",
                                 headers={"Content-Disposition": f'attachment; filename="{name}.md"'})

    @app.delete("/api/research/{jid}")
    def delete(jid: str, request: Request):
        own(request, jid)
        if jid in r.running:
            r.running[jid].set()
        store.delete(jid)
        return {"ok": True}
