"""Optional cross-encoder reranking.

Two backends, both in-process (Ollama has no rerank endpoint):

- FlashRank (default; ONNX, no PyTorch): `rerank_model: ms-marco-MiniLM-L-12-v2` (~34 MB) or another
  FlashRank model name. Install with: pip install -r requirements-rerank.txt
- sentence-transformers CrossEncoder: `rerank_model: cross-encoder:BAAI/bge-reranker-v2-m3`
  (Apache 2.0, multilingual, ~568M, stronger but slower on CPU). Install with:
  pip install -r requirements-rerank-ce.txt. The revision can be pinned with `rerank_revision`;
  remote code is never executed (trust_remote_code=False).

Models are downloaded once, then everything is local.
"""
from __future__ import annotations

import logging
import math
import threading

log = logging.getLogger("rag.rerank")
CE_PREFIX = "cross-encoder:"


class Reranker:
    def __init__(self, model: str, cache_dir: str, mode: str = "auto", revision: str | None = None):
        self.model, self.cache_dir, self.revision = model, cache_dir, revision or None
        self.backend = "cross-encoder" if model.startswith(CE_PREFIX) else "flashrank"
        self.enabled = False
        self._ranker = None
        self._lock = threading.Lock()
        if mode == "off":
            return
        try:
            if self.backend == "cross-encoder":
                import sentence_transformers  # noqa: F401
            else:
                import flashrank  # noqa: F401
            self.enabled = True
        except ImportError:
            req = "requirements-rerank-ce.txt" if self.backend == "cross-encoder" else "requirements-rerank.txt"
            if mode == "on":
                raise SystemExit(f"rerank: on, but the {self.backend} package is not installed. Run: pip install -r {req}")
            log.info("Reranker not installed (optional): pip install -r %s", req)

    def _load(self):
        if self.backend == "cross-encoder":
            from sentence_transformers import CrossEncoder

            return CrossEncoder(self.model[len(CE_PREFIX):], revision=self.revision, trust_remote_code=False,
                                cache_folder=self.cache_dir, max_length=512)
        from flashrank import Ranker

        return Ranker(model_name=self.model, cache_dir=self.cache_dir)

    def rerank(self, query: str, passages: list[dict]) -> list[float] | None:
        """Scores (0-1, higher is better) aligned with `passages`, or None if unavailable."""
        if not self.enabled or not passages:
            return None
        try:
            with self._lock:
                if self._ranker is None:
                    self._ranker = self._load()
                if self.backend == "cross-encoder":
                    raw = self._ranker.predict([(query, p["text"]) for p in passages], show_progress_bar=False)
                    return [1 / (1 + math.exp(-float(s))) if not 0 <= float(s) <= 1 else float(s) for s in raw]
                from flashrank import RerankRequest

                ranked = self._ranker.rerank(RerankRequest(
                    query=query, passages=[{"id": i, "text": p["text"]} for i, p in enumerate(passages)]))
            scores = [0.0] * len(passages)
            for r in ranked:
                scores[int(r["id"])] = float(r["score"])
            return scores
        except Exception as e:  # e.g. the model could not be downloaded
            log.warning("Reranking failed, continuing without it: %s", e)
            self.enabled = False
            return None


_CACHE: dict[tuple, Reranker] = {}
_CACHE_LOCK = threading.Lock()


def get_reranker(model: str, cache_dir: str, revision: str | None = None) -> Reranker:
    """A shared Reranker per model (Search Lab compares several without reloading them)."""
    key = (model, revision)
    with _CACHE_LOCK:
        if key not in _CACHE:
            _CACHE[key] = Reranker(model, cache_dir, "auto", revision)
        return _CACHE[key]
