"""Hybrid search options (weighted RRF, convex fusion, adaptive weights, MMR) and the Search Lab API."""
import dataclasses

import pytest

from test_access import client_for, kb  # noqa: F401  (kb is a fixture)
from test_pipeline import env, make_client  # noqa: F401  (env is a fixture)

from rag.config import Config
from rag.index import fuse, fusion_weights, mmr
from rag.reranker import Reranker, get_reranker

CFG = Config(paths=[], extensions=set(), ignore=set())


def test_adaptive_weights():
    assert fusion_weights("ERR_CONN_REFUSED on startup", CFG)["bm25"] > fusion_weights("startup", CFG)["dense"]
    assert fusion_weights('"exact phrase" lookup', CFG)["bm25"] == 1.5
    long_q = fusion_weights("How do we roll back a failed production deploy on the payments service?", CFG)
    assert long_q["dense"] > long_q["bm25"]
    off = dataclasses.replace(CFG, adaptive_fusion=False)
    assert fusion_weights("ERR_CONN_REFUSED", off) == {"dense": 1.0, "bm25": 1.0}
    convex = dataclasses.replace(CFG, fusion="convex", fusion_alpha=0.8, adaptive_fusion=False)
    assert fusion_weights("x", convex) == {"dense": 0.8, "bm25": pytest.approx(0.2)}


def test_rrf_and_convex_fusion():
    dense = [{"id": "a", "dense": 0.9, "text": ""}, {"id": "b", "dense": 0.5, "text": ""}]
    bm25 = [{"id": "b", "bm25": 8.0, "text": ""}, {"id": "c", "bm25": 2.0, "text": ""}]
    rrf = fuse([("dense", dense), ("bm25", bm25)], "rrf", {"dense": 1, "bm25": 1}, 60)
    assert rrf[0]["id"] == "b"  # found by both
    assert rrf[0]["dense_rank"] == 2 and rrf[0]["bm25_rank"] == 1
    heavy = fuse([("dense", dense), ("bm25", bm25)], "rrf", {"dense": 1, "bm25": 3}, 60)
    assert [h["id"] for h in heavy][:2] == ["b", "c"]
    conv = fuse([("dense", dense), ("bm25", bm25)], "convex", {"dense": 0.5, "bm25": 0.5}, 60)
    scores = {h["id"]: h["rrf"] for h in conv}
    assert scores == {"a": 0.5, "b": 0.5, "c": 0.0}  # min-max per retriever, weighted sum
    twice = fuse([("dense", dense), ("dense", dense)], "convex", {"dense": 1}, 60)
    assert {h["id"]: h["rrf"] for h in twice}["a"] == 1.0  # best score per retriever, not summed per query


def test_mmr_demotes_near_duplicates():
    ranked = [{"id": "1", "rrf": 1.0, "text": "orders topic retention seven days broker"},
              {"id": "2", "rrf": 0.95, "text": "orders topic retention seven days broker"},
              {"id": "3", "rrf": 0.6, "text": "payments topic keeps thirty days"}]
    assert [h["id"] for h in mmr(ranked, 0.5, 3)] == ["1", "3", "2"]
    assert [h["id"] for h in mmr(ranked, 1.0, 3)] == ["1", "2", "3"]  # lambda 1 = relevance only


def test_reranker_backends(tmp_path):
    ce = Reranker("cross-encoder:BAAI/bge-reranker-v2-m3", str(tmp_path), "auto", "abc123")
    assert ce.backend == "cross-encoder" and ce.revision == "abc123"
    assert get_reranker("x", str(tmp_path)) is get_reranker("x", str(tmp_path))


def test_compare_api(env):
    c = make_client(env["cfg"], env["llm"])
    opts = c.get("/api/searchlab/options").json()
    assert opts["defaults"]["retrieval_mode"] == "hybrid" and opts["rerank_models"][0]["configured"]
    r = c.post("/api/searchlab/compare", json={"query": "orders topic retention", "k": 5,
                                               "a": {"retrieval_mode": "hybrid"},
                                               "b": {"retrieval_mode": "keyword", "fusion": "convex", "mmr_lambda": 0.7}})
    d = r.json()
    assert r.status_code == 200 and d["a"]["hits"][0]["name"] == "kafka.md"
    top = d["a"]["hits"][0]
    assert top["dense"] is not None and top["dense_rank"] and "other_rank" in top
    assert all(h["dense"] is None for h in d["b"]["hits"])  # keyword-only side
    assert 0 <= d["overlap"] <= 5 and d["b"]["trace"]["fusion"] == "convex"
    bad = c.post("/api/searchlab/compare", json={"query": "x", "a": {"rerank_model": "evil/model"}})
    assert bad.status_code == 400
    assert env["cfg"].retrieval_mode == "hybrid" and env["cfg"].mmr_lambda == 0  # live settings untouched


def test_lab_respects_access(kb):
    eli = client_for(kb, "eli")
    d = eli.post("/api/searchlab/compare", json={"query": "salary band level five", "a": {}, "b": {"retrieval_mode": "keyword"}}).json()
    assert all("salaries" not in h["source"] for side in ("a", "b") for h in d[side]["hits"])
