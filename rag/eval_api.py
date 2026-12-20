"""Eval dashboard API: datasets, synthetic generation + review, runs, comparisons, online metrics, feedback.

Test data can contain document content, so the dashboard is for admins and the `evaluator` group.
Feedback (thumbs up/down on an answer) is open to every signed-in user.
"""
from __future__ import annotations

import threading
import time
import uuid

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .context import AppContext
from .evals import EvalStore, Runner, compare, generate_cases, online_metrics
from .pipeline import Pipeline

EVALUATOR = "evaluator"


class NewDataset(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class ImportBody(BaseModel):
    yaml: str = Field(max_length=2_000_000)


class CaseChange(BaseModel):
    status: str | None = Field(default=None, pattern=r"^(active|review|rejected|deleted)$")
    item: dict | None = None


class GenerateBody(BaseModel):
    n: int = Field(default=10, ge=1, le=100)
    files: list[str] = Field(default_factory=list, max_length=200)
    closed_book_check: bool = True
    with_unanswerable: bool = True


class RunBody(BaseModel):
    dataset: int
    kind: str = Field(default="retrieval", pattern=r"^(retrieval|answers)$")
    name: str = Field(default="", max_length=80)
    overrides: dict = Field(default_factory=dict)
    preset: str = Field(default="", pattern=r"^(|plain|full)$")
    judge: bool = False


class Feedback(BaseModel):
    trace_id: str = Field(min_length=4, max_length=64)
    thumb: int
    comment: str = Field(default="", max_length=1000)


class FromSearch(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    expect: list[str] = Field(min_length=1, max_length=20)
    dataset: str = Field(default="search-lab", max_length=80)


def install(app: FastAPI, ctx: AppContext):
    store = EvalStore(ctx.cfg.data_dir / "eval.sqlite")
    runner = Runner(store, ctx.cfg, ctx.llm, ctx.indexer, ctx.indexer.reranker,
                    lambda rcfg, view: Pipeline(rcfg, ctx.llm, view, ctx.indexer.reranker))
    ctx.extras["eval_store"] = store
    ctx.extras["modes"].add("eval")
    jobs: dict[str, dict] = {}

    def evaluator(request: Request):
        p = ctx.principal(request)
        if not (p.admin or EVALUATOR in p.groups):
            ctx.audit(request, "denied", request.url.path, "denied")
            raise HTTPException(403, "admins and the evaluator group only")
        return p

    def ds_or_404(ds: int):
        if not any(d["id"] == ds for d in store.datasets()):
            raise HTTPException(404, "no such dataset")

    @app.post("/api/feedback")
    def feedback(body: Feedback, request: Request):
        store.feedback(body.trace_id, ctx.principal(request).name, body.thumb, body.comment)
        return {"ok": True}

    @app.get("/api/eval/datasets")
    def datasets(request: Request):
        evaluator(request)
        return {"datasets": store.datasets()}

    @app.post("/api/eval/datasets")
    def new_dataset(body: NewDataset, request: Request):
        evaluator(request)
        return {"id": store.dataset_id(body.name)}

    @app.post("/api/eval/datasets/{ds}/import")
    def import_yaml(ds: int, body: ImportBody, request: Request):
        evaluator(request)
        ds_or_404(ds)
        try:
            items = yaml.safe_load(body.yaml) or []
        except yaml.YAMLError as e:
            raise HTTPException(400, f"not valid YAML: {e}") from None
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            raise HTTPException(400, "expected a list of {question, expect, ...} entries")
        return {"added": store.add_cases(ds, items)}

    @app.get("/api/eval/datasets/{ds}/export")
    def export(ds: int, request: Request):
        evaluator(request)
        ds_or_404(ds)
        return PlainTextResponse(store.export_yaml(ds), media_type="text/yaml")

    @app.get("/api/eval/datasets/{ds}/cases")
    def cases(ds: int, request: Request, status: str = "active"):
        evaluator(request)
        return {"cases": store.cases(ds, status or None)}

    @app.patch("/api/eval/cases/{case_id}")
    def change_case(case_id: int, body: CaseChange, request: Request):
        evaluator(request)
        store.set_case(case_id, body.status, body.item)
        return {"ok": True}

    @app.post("/api/eval/datasets/{ds}/generate")
    def generate(ds: int, body: GenerateBody, request: Request):
        evaluator(request)
        ds_or_404(ds)
        job = uuid.uuid4().hex[:12]
        jobs[job] = {"status": "running", "started": time.time(), "added": 0}

        def go():
            try:
                items = generate_cases(ctx.indexer, ctx.llm, body.n, body.files or None,
                                       closed_book_check=body.closed_book_check,
                                       with_unanswerable=body.with_unanswerable)
                jobs[job].update(status="done", added=store.add_cases(ds, items, status="review"))
            except Exception as e:
                jobs[job].update(status="failed", error=str(e)[:300])

        threading.Thread(target=go, daemon=True, name="rag-eval-gen").start()
        return {"job": job}

    @app.get("/api/eval/jobs/{job}")
    def job_status(job: str, request: Request):
        evaluator(request)
        if job not in jobs:
            raise HTTPException(404, "no such job")
        return jobs[job]

    @app.post("/api/eval/runs")
    def start_run(body: RunBody, request: Request):
        p = evaluator(request)
        ds_or_404(body.dataset)
        overrides = dict(body.overrides)
        if body.preset == "plain":
            from .evals import PLAIN
            overrides = {**PLAIN, **overrides}
        try:
            run = runner.start(body.dataset, body.name or (body.preset or body.kind), body.kind, overrides, p.name,
                               body.judge)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        ctx.audit(request, "eval.run", str(run), "ok", {"dataset": body.dataset, "kind": body.kind})
        return {"run": run}

    @app.get("/api/eval/runs")
    def runs(request: Request, dataset: int | None = None):
        evaluator(request)
        return {"runs": store.runs(dataset)}

    @app.get("/api/eval/runs/{run}")
    def run_detail(run: int, request: Request):
        evaluator(request)
        r = store.run(run)
        if not r:
            raise HTTPException(404, "no such run")
        res = store.results(run)
        return {"run": r, "results": [{"case": c, **v} for c, v in sorted(res.items())]}

    @app.post("/api/eval/runs/{run}/cancel")
    def cancel(run: int, request: Request):
        evaluator(request)
        runner.cancel(run)
        return {"ok": True}

    @app.get("/api/eval/compare")
    def compare_runs(a: int, b: int, request: Request):
        evaluator(request)
        return compare(store, a, b)

    @app.get("/api/eval/online")
    def online(request: Request, days: int = 14):
        evaluator(request)
        return online_metrics(ctx.cfg.data_dir / "queries.jsonl", store, max(1, min(days, 90)))

    @app.post("/api/eval/cases/from-search")
    def from_search(body: FromSearch, request: Request):
        evaluator(request)
        ds = store.dataset_id(body.dataset, "search-lab")
        store.add_cases(ds, [{"question": body.question, "expect": body.expect if len(body.expect) > 1 else body.expect[0],
                              "tags": ["search-lab"]}])
        return {"dataset": ds}
