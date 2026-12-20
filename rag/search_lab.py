"""Search Lab: run one query through two retrieval variants side by side.

Each side can change the retriever (hybrid / dense / keyword), fusion (weighted RRF or convex), the
query-adaptive weights, RRF k, candidates per retriever, the reranker (off, the configured one, or one
listed in `lab_rerank_models`), MMR diversity and the per-file cap. The response shows every stage:
dense rank and score, BM25 rank and score, fused score, rerank score, final rank, plus overlap@k and
rank changes between the two sides. Results respect the caller's access rights. Relevant results can
be saved as test cases for the Eval tab.
"""
from __future__ import annotations

import copy
import dataclasses
import time

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .citations import locate
from .context import AppContext
from .reranker import get_reranker


class Variant(BaseModel):
    retrieval_mode: str = Field(default="hybrid", pattern=r"^(hybrid|dense|keyword)$")
    fusion: str = Field(default="rrf", pattern=r"^(rrf|convex)$")
    fusion_alpha: float = Field(default=0.5, ge=0, le=1)
    adaptive_fusion: bool = True
    rrf_k: int = Field(default=60, ge=1, le=1000)
    candidates: int = Field(default=30, ge=5, le=200)
    rerank: bool = True
    rerank_model: str = Field(default="", max_length=200)
    mmr_lambda: float = Field(default=0.0, ge=0, le=1)
    max_per_file: int = Field(default=3, ge=1, le=50)


class Compare(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=10, ge=1, le=50)
    a: Variant = Variant()
    b: Variant = Variant()


def install(app: FastAPI, ctx: AppContext):
    cfg, indexer = ctx.cfg, ctx.indexer
    ctx.extras["modes"].add("search")
    models_dir = str(cfg.data_dir / "models")

    def allowed_models() -> list[str]:
        return list(dict.fromkeys([cfg.rerank_model, *cfg.lab_rerank_models]))

    @app.get("/api/searchlab/options")
    def options(request: Request):
        return {
            "rerank_models": [{"name": m, "configured": m == cfg.rerank_model,
                               "available": (indexer.reranker.enabled if m == cfg.rerank_model
                                             else get_reranker(m, models_dir, cfg.rerank_revision or None).enabled)}
                              for m in allowed_models()],
            "defaults": {k: getattr(cfg, k) for k in Variant.model_fields if hasattr(cfg, k)} | {
                "rerank": bool(indexer.reranker and indexer.reranker.enabled), "rerank_model": cfg.rerank_model},
            "embed_model": cfg.embed_model,
        }

    def run(v: Variant, query: str, k: int, acl) -> dict:
        model = v.rerank_model or cfg.rerank_model
        if model not in allowed_models():
            raise HTTPException(400, f"reranker {model!r} is not in lab_rerank_models")
        reranker = indexer.reranker if model == cfg.rerank_model else get_reranker(model, models_dir,
                                                                                    cfg.rerank_revision or None)
        view = copy.copy(indexer)  # same index, variant settings; live chat is unaffected
        view.cfg = dataclasses.replace(cfg, retrieval_mode=v.retrieval_mode, fusion=v.fusion,
                                       fusion_alpha=v.fusion_alpha, adaptive_fusion=v.adaptive_fusion,
                                       rrf_k=v.rrf_k, candidates=v.candidates, mmr_lambda=v.mmr_lambda,
                                       max_per_file=v.max_per_file)
        t0 = time.time()
        res = view.search(query, k=k, rerank=v.rerank, reranker=reranker, acl=acl)
        hits = [{"rank": i, "id": h["id"], "name": h["name"], "source": h["source"], "heading": h.get("heading", ""),
                 "dense": h.get("dense"), "dense_rank": h.get("dense_rank"), "bm25": h.get("bm25"),
                 "bm25_rank": h.get("bm25_rank"), "fused": h.get("fused"), "rerank": h.get("rerank"),
                 "score": h.get("score"), "preview": h["text"][:300], **locate(h)}
                for i, h in enumerate(res["hits"], 1)]
        return {"hits": hits, "grade": res["grade"], "best": res["best"], "trace": res["trace"],
                "ms": round((time.time() - t0) * 1000), "reranker": model if res["trace"]["reranked"] else None}

    @app.post("/api/searchlab/compare")
    def compare(body: Compare, request: Request):
        acl = ctx.acl(ctx.principal(request))
        a, b = run(body.a, body.query, body.k, acl), run(body.b, body.query, body.k, acl)
        ra = {h["id"]: h["rank"] for h in a["hits"]}
        rb = {h["id"]: h["rank"] for h in b["hits"]}
        for h in a["hits"]:
            h["other_rank"] = rb.get(h["id"])
        for h in b["hits"]:
            h["other_rank"] = ra.get(h["id"])
        both = set(ra) & set(rb)
        return {"query": body.query, "a": a, "b": b, "overlap": len(both), "k": body.k,
                "jaccard": len(both) / len(set(ra) | set(rb)) if ra or rb else None}
