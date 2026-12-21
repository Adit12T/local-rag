"""Incremental index and hybrid retrieval.

Indexing: only files that are new or whose content changed are re-chunked and
re-embedded; files that disappear are removed.

Retrieval: dense vectors (Chroma) + BM25 keywords (SQLite FTS5), merged with
reciprocal rank fusion, optionally reranked by a cross-encoder, then capped
per file. `abstain` is set when nothing retrieved looks relevant.
"""
import hashlib
import logging
import os
import re
import threading
import time
from collections import deque
from pathlib import Path


from .access import AccessPolicy
from .config import Config
from .loaders import SEP, build_chunks
from .store import Store

log = logging.getLogger("rag.index")

INDEX_VERSION = "4"  # bump when chunking or stored fields change, to force a rebuild
COLLECTION = "documents_v2"


_CODEY = re.compile(r"[A-Za-z]+[A-Z_][A-Za-z0-9_]*|\w+\.\w+|\w*\d\w*|[A-Z]{2,}")
_QUESTION = re.compile(r"^\s*(how|why|what|when|where|which|who|explain|describe|compare|can|should|is|are|does)\b", re.I)


def fusion_weights(query: str, cfg) -> dict:
    """Retriever weights for this query. Exact tokens (quoted text, identifiers, error codes, version
    numbers) favour keywords; long natural-language questions favour vectors."""
    if cfg.fusion == "convex":
        w = {"dense": cfg.fusion_alpha, "bm25": 1 - cfg.fusion_alpha}
    else:
        w = {"dense": 1.0, "bm25": 1.0}
    if not cfg.adaptive_fusion:
        return w
    words = re.findall(r"\S+", query)
    exact = '"' in query or "`" in query or any(_CODEY.fullmatch(t.strip("?.,:;()'")) for t in words)
    if exact:
        w["bm25"] *= 1.5
    elif len(words) >= 7 and _QUESTION.match(query):
        w["dense"] *= 1.3
    elif len(words) <= 2:
        w["bm25"] *= 1.2
    return w


def fuse(rankings: list[tuple[str, list[dict]]], method: str, weights: dict, rrf_k: int) -> list[dict]:
    """Merge retriever rankings. rrf: weighted reciprocal rank fusion, summed over every ranking.
    convex: per retriever, the chunk's best min-max-normalised score (dense similarity or BM25),
    then the weighted sum over retrievers. Keeps per-retriever ranks for inspection."""
    pool: dict[str, dict] = {}
    best_norm: dict[str, dict[str, float]] = {}
    for kind, results in rankings:
        w = weights.get(kind, 1.0)
        raw = [h.get(kind, 0.0) for h in results]
        lo, hi = (min(raw), max(raw)) if raw else (0.0, 0.0)
        for rank, hit in enumerate(results, 1):
            entry = pool.setdefault(hit["id"], {**hit, "rrf": 0.0})
            for f in ("dense", "bm25"):
                if f in hit:
                    entry[f] = max(entry.get(f, hit[f]), hit[f])
            entry[kind + "_rank"] = min(entry.get(kind + "_rank", rank), rank)
            if method == "convex":
                norm = (hit.get(kind, 0.0) - lo) / (hi - lo) if hi > lo else 1.0
                b = best_norm.setdefault(hit["id"], {})
                b[kind] = max(b.get(kind, 0.0), norm)
            else:
                entry["rrf"] += w / (rrf_k + rank)
    if method == "convex":
        for cid, per in best_norm.items():
            pool[cid]["rrf"] = sum(weights.get(k, 1.0) * v for k, v in per.items())
    return sorted(pool.values(), key=lambda h: h["rrf"], reverse=True)


def _wordset(text: str) -> set:
    return set(re.findall(r"\w{3,}", text.lower()))


def mmr(ranked: list[dict], lam: float, n: int) -> list[dict]:
    """Maximal marginal relevance with lexical (Jaccard) redundancy: cheap, needs no vectors, and
    works for keyword-only hits too. Relevance = the current ranking score, normalised."""
    key = "rerank" if "rerank" in ranked[0] else "rrf"
    top = max(h.get(key, 0) for h in ranked) or 1.0
    sets = [_wordset(h["text"]) for h in ranked]
    chosen, left = [], list(range(len(ranked)))
    while left and len(chosen) < n:
        def gain(i):
            red = max((len(sets[i] & sets[j]) / (len(sets[i] | sets[j]) or 1) for j in chosen), default=0.0)
            return lam * ranked[i].get(key, 0) / top - (1 - lam) * red
        best = max(left, key=gain)
        chosen.append(best)
        left.remove(best)
    return [ranked[i] for i in chosen] + [ranked[i] for i in left]


def _is_under(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent.rstrip(os.sep) + os.sep)


class Indexer:
    def __init__(self, cfg: Config, embedder, reranker=None, ocr=None, media="auto"):
        self.cfg = cfg
        self.ocr = ocr
        if media == "auto":  # every way of opening the index (server, CLI eval) must agree on the chunking
            media = None
            if getattr(cfg, "multimodal", False):
                from .media import Media
                media = Media(cfg, embedder, cfg.data_dir)
        self.media = media  # tables + images (rag/media.py), optional
        if media is not None:
            media.indexer = self
        self.embedder = embedder  # .embed_documents(list[str]), .embed_query(str), .signature
        self.reranker = reranker
        self.upload_dir: Path | None = None  # set by the server when uploads are on
        self.policy = AccessPolicy(False)    # replaced by the server when access control is on
        self.listeners: list = []           # called as listener(action, path) after a file changes
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(cfg.data_dir / "index.sqlite")
        self.lock = threading.RLock()
        self.events: deque = deque(maxlen=50)  # recent index changes, shown in the UI
        self.generation = 0  # changes whenever content or access labels change; answer caches key on it
        self.busy = False
        self.last_sync: float | None = None
        if not self.store.fts and cfg.retrieval_mode != "dense":
            log.warning("SQLite FTS5 is not available in this Python build; using dense retrieval only")

        # Vectors and chunks from a different model / prefix / chunker are not comparable: rebuild.
        signature = "|".join([INDEX_VERSION, embedder.signature, str(cfg.chunk_chars), str(cfg.chunk_overlap),
                              str(cfg.code_chunk_chars), f"ocr={bool(ocr and ocr.enabled)}",
                              media.signature() if media is not None else "media=0"])
        previous = self.store.meta("signature")
        self.col = self._open_vectors(cfg, rebuild=previous != signature)
        if previous != signature:
            if previous:
                log.warning("Index settings changed; rebuilding the index")
            self.store.clear()
        self.store.meta("signature", signature)

    @staticmethod
    def _open_vectors(cfg: Config, rebuild: bool):
        """Chroma on disk (default) or Postgres + pgvector (e.g. Supabase); both expose the same calls."""
        if cfg.vector_store == "pgvector":
            from .pgvector_store import PgVectorCollection
            col = PgVectorCollection(cfg.pgvector_url or os.environ.get("SUPABASE_DB_URL", ""), cfg.pgvector_namespace)
            if rebuild:
                col.reset()
            return col
        import chromadb  # only when used: pgvector setups never load it (or its orjson dependency)
        client = chromadb.PersistentClient(path=str(cfg.data_dir / "chroma"))
        if rebuild:
            for name in (COLLECTION, "documents"):  # "documents" = pre-v2 collection
                try:
                    client.delete_collection(name)
                except Exception:
                    pass
        return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    # ---------- what are we allowed to read? ----------

    def _root_of(self, real: str) -> Path | None:
        return next((r for r in self.cfg.paths if _is_under(real, str(r))), None)

    def is_allowed(self, path: Path) -> bool:
        """True only for supported files that really live inside a configured path."""
        try:
            real = path.resolve()
            if not real.is_file() or real.suffix.lower() not in self.cfg.extensions:
                return False
            root = self._root_of(str(real))
            if root is None:  # outside the allowed paths (e.g. a symlink pointing elsewhere)
                return False
            if root.is_dir() and any(part in self.cfg.ignore for part in real.relative_to(root).parts):
                return False
            return real.stat().st_size <= self.cfg.max_file_mb * 1024 * 1024
        except OSError:
            return False

    def _walk(self, scope: Path):
        if scope.is_file():
            yield scope
            return
        for dirpath, dirnames, filenames in os.walk(scope, followlinks=False):
            dirnames[:] = [d for d in dirnames if d not in self.cfg.ignore]
            for name in filenames:
                yield Path(dirpath) / name

    # ---------- indexing ----------

    def _embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys = [Store.cache_key(self.embedder.signature, t) for t in texts]
        cached = self.store.cache_get(keys)
        missing = {k: t for k, t in zip(keys, texts) if k not in cached}
        if missing:
            fresh = dict(zip(missing, self.embedder.embed_documents(list(missing.values()))))
            self.store.cache_put(fresh)
            cached.update(fresh)
        return [cached[k] for k in keys]

    def index_file(self, path: Path, force: bool = False) -> str:
        """Index one file if new/changed. Returns added | updated | unchanged | skipped | removed.
        `force` re-writes it even if unchanged (used when its access label changed; vectors come
        from the embedding cache, so nothing is re-embedded)."""
        if not self.is_allowed(path):
            return self.remove_path(path) and "removed" or "skipped"
        real = path.resolve()
        key = str(real)
        with self.lock:
            try:
                st = real.stat()
                known = self.store.get(key)
                label = self.policy.label(key)
                if known and known[3] != label and known[0] == st.st_mtime and known[1] == st.st_size:
                    self._relabel_in_place(key, label)  # only the access label changed
                    return "relabelled"
                if known and not force and known[0] == st.st_mtime and known[1] == st.st_size:
                    return "unchanged"
                sha = hashlib.sha256(real.read_bytes()).hexdigest()
                if known and not force and known[2] == sha and known[3] == label:  # touched but content identical
                    self.store.touch(key, st.st_mtime, st.st_size)
                    return "unchanged"
                root = self._root_of(key)
                where = root.name if root.is_file() else f"{root.name}/{real.relative_to(root).as_posix()}"
                if self.media is not None and self.media.replaces_text(real):
                    chunks = self.media.sections(real)  # spreadsheets, CSV, images: tables/figures only
                else:
                    chunks = build_chunks(real, self.cfg.chunk_chars, self.cfg.chunk_overlap, self.cfg.code_chunk_chars,
                                          self.ocr)
                    if self.media is not None:
                        chunks += self.media.sections(real)
                # A one-line "where am I" header is embedded with each chunk so it keeps its context.
                vectors = self._embed_documents(
                    [f"File: {where}{SEP + h if h else ''}\n\n{t}" for h, t in chunks]) if chunks else []
            except Exception as e:  # unreadable / half-written file, or Ollama down: retried on next event/rescan
                log.warning("Could not index %s: %s", key, e)
                self._event("error", key, str(e))
                return "skipped"

            prefix = hashlib.sha1(key.encode()).hexdigest()[:20]
            rows = [{"id": f"{prefix}:{i}", "text": t, "heading": h, "name": real.name, "path": key,
                     "root": str(root), "ext": real.suffix.lower(), "ord": i} for i, (h, t) in enumerate(chunks)]
            self.store.replace_file(key, st.st_mtime, st.st_size, sha, rows, label)  # marked pending
            self.col.delete(where={"source": key})
            for i in range(0, len(rows), 2000):
                part = rows[i : i + 2000]
                self.col.add(
                    ids=[r["id"] for r in part],
                    documents=[r["text"] for r in part],
                    embeddings=vectors[i : i + 2000],
                    metadatas=[{"source": key, "name": r["name"], "heading": r["heading"], "chunk": r["ord"],
                                "root": r["root"], "ext": r["ext"], "mtime": st.st_mtime, "acl": label}
                               for r in part],
                )
            self.store.clear_pending(key)

            action = "relabelled" if (known and known[2] == sha) else "updated" if known else "added"
            if not chunks:
                self._event("warning", key, "no extractable text" + (" (scanned PDF?)" if key.endswith(".pdf") else ""))
            else:
                self._event(action, key)
            log.info("%s %s (%d chunks)", action, key, len(chunks))
            return action

    def remove_path(self, path: Path) -> int:
        """Drop a deleted file, or everything under a deleted folder. Returns files removed."""
        key = str(Path(os.path.abspath(path)))
        removed = 0
        with self.lock:
            for known in self.store.paths():
                if _is_under(known, key):
                    self.col.delete(where={"source": known})
                    self.store.delete_file(known)
                    if self.media is not None:
                        self.media.store.forget(known)
                    self._event("removed", known)
                    log.info("removed %s", known)
                    removed += 1
        return removed

    def sync(self, scope: Path | None = None) -> dict:
        """Bring the index in line with disk, for everything or just one subtree."""
        scopes = [scope] if scope else self.cfg.paths
        stats = {"added": 0, "updated": 0, "relabelled": 0, "removed": 0, "unchanged": 0, "skipped": 0}
        self.busy = True
        try:
            for root in scopes:
                seen = set()
                if root.exists():
                    for f in self._walk(root):
                        if self.is_allowed(f):
                            seen.add(str(f.resolve()))
                            stats[self.index_file(f)] += 1
                for known in self.store.paths():
                    if _is_under(known, str(root)) and known not in seen:
                        stats["removed"] += self.remove_path(Path(known))
            if scope is None:
                # paths taken out of config.yaml are no longer allowed: forget them
                for known in self.store.paths():
                    if self._root_of(known) is None:
                        stats["removed"] += self.remove_path(Path(known))
                self.store.cache_prune()
                self.last_sync = time.time()
        finally:
            self.busy = False
        return stats

    # ---------- retrieval ----------

    def _dense(self, query: str, n: int, roots, exts, files=None, acl=None) -> list[dict]:
        total = self.col.count()
        if total == 0 or acl == []:
            return []
        conds = [{f: {"$in": v}} for f, v in (("root", roots), ("ext", exts), ("source", files), ("acl", acl)) if v]
        where = None if not conds else conds[0] if len(conds) == 1 else {"$and": conds}
        res = self.col.query(query_embeddings=[self.embedder.embed_query(query)], n_results=min(n, total), where=where)
        return [
            {"id": i, "text": doc, "source": m["source"], "name": m["name"], "heading": m.get("heading", ""),
             "chunk": m["chunk"], "dense": round(1 - dist, 3)}
            for i, doc, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def search(self, query: str, k: int | None = None, roots: list[str] | None = None,
               exts: list[str] | None = None, mode: str | None = None, rerank: bool = True,
               extra_queries: list[str] | None = None, dense_texts: list[str] | None = None,
               files: list[str] | None = None, acl: list[str] | None = None, reranker=None) -> dict:
        """Hybrid search for `query` (plus any alternative phrasings), graded CRAG-style.

        Every query contributes a dense and a keyword ranking; `dense_texts` (e.g. a HyDE passage)
        contribute dense rankings only. All rankings are fused with RRF, then reranked against
        `query`. Returns {"hits", "grade", "best", "abstain", "trace"}, where grade is
        correct | ambiguous | incorrect.

        `acl` is the access pre-filter: only chunks whose label is in the list are considered at all
        (None = no filter, [] = nothing readable). It is applied inside both retrievers, before ranking.
        """
        cfg, t0 = self.cfg, time.time()
        k = k or cfg.top_k
        mode = mode or cfg.retrieval_mode
        if not self.store.fts:
            mode = "dense"
        queries = list(dict.fromkeys([query, *(q for q in extra_queries or [] if q and q.strip())]))
        rankings, dense_n, keyword_n, keyword_hit = [], 0, 0, False
        for q in queries:
            if mode != "keyword":
                rankings.append(("dense", self._dense(q, cfg.candidates, roots, exts, files, acl)))
                dense_n += len(rankings[-1][1])
            if mode != "dense":
                rankings.append(("bm25", self.store.keyword_search(q, cfg.candidates, roots, exts, files, acl)))
                keyword_n += len(rankings[-1][1])
                keyword_hit = keyword_hit or bool(rankings[-1][1])
        if mode != "keyword":
            for text in dense_texts or []:
                rankings.append(("dense", self._dense(text, cfg.candidates, roots, exts, files, acl)))

        weights = fusion_weights(query, cfg) if mode == "hybrid" else {"dense": 1.0, "bm25": 1.0}
        ranked = fuse(rankings, cfg.fusion, weights, cfg.rrf_k)[: cfg.candidates]
        t_retrieve = time.time()

        reranker = reranker or self.reranker
        scores = reranker.rerank(query, ranked) if (rerank and reranker) else None
        if scores is not None:
            for hit, s in zip(ranked, scores):
                hit["rerank"] = round(s, 4)
            ranked.sort(key=lambda h: h["rerank"], reverse=True)
            best = ranked[0]["rerank"] if ranked else 0.0
            if not ranked or best < cfg.rerank_min_score:
                grade = "incorrect"
            else:
                grade = "correct" if best >= cfg.crag_correct_score else "ambiguous"
                # per-chunk evaluation: chunks the reranker scores as irrelevant are not passed on
                ranked = [h for h in ranked if h["rerank"] >= cfg.rerank_min_score]
        else:
            best = max((h.get("dense", 0) for h in ranked), default=0.0)
            if not ranked or (not keyword_hit and best < cfg.min_dense_score):
                grade = "incorrect"
            else:
                grade = "correct" if best >= cfg.crag_correct_dense else "ambiguous"

        if cfg.mmr_lambda > 0 and len(ranked) > 2:
            ranked = mmr(ranked, cfg.mmr_lambda, k * 2)
        hits, per_file = [], {}
        # diversity: at most max_per_file chunks from one file, unless the user picked a few documents
        cap = k if files and len(files) <= 3 else cfg.max_per_file
        for hit in ranked:
            if per_file.get(hit["source"], 0) < cap:
                per_file[hit["source"]] = per_file.get(hit["source"], 0) + 1
                hit["rrf"] = round(hit["rrf"], 4)
                hit["fused"] = hit["rrf"]
                hit["score"] = hit.get("rerank", hit["rrf"])
                hit["query"] = query
                hits.append(hit)
            if len(hits) == k:
                break
        return {
            "hits": hits,
            "grade": grade,
            "best": round(float(best), 4),
            "abstain": grade == "incorrect",
            "trace": {"mode": mode, "reranked": scores is not None, "queries": len(queries),
                      "fusion": cfg.fusion, "weights": {k: round(v, 2) for k, v in weights.items()},
                      "mmr": cfg.mmr_lambda,
                      "dense_n": dense_n, "keyword_n": keyword_n,
                      "retrieve_ms": round((t_retrieve - t0) * 1000), "rerank_ms": round((time.time() - t_retrieve) * 1000)},
        }

    def neighbors(self, hit: dict, span: int = 1) -> tuple[list[dict], list[dict]]:
        """Adjacent chunks (before, after) from the same file and section, nearest first."""
        prefix, _, ordinal = hit["id"].rpartition(":")
        try:
            ordinal = int(ordinal)
        except ValueError:
            return [], []
        wanted = [o for d in range(1, span + 1) for o in (ordinal - d, ordinal + d) if o >= 0]
        if not wanted:
            return [], []
        got = self.col.get(ids=[f"{prefix}:{o}" for o in wanted], include=["documents", "metadatas"])
        found = {}
        for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"]):
            if meta.get("source") == hit["source"] and meta.get("heading", "") == hit.get("heading", ""):
                found[int(cid.rpartition(":")[2])] = {"id": cid, "text": doc}
        before = [found[o] for o in range(ordinal - 1, ordinal - span - 1, -1) if o in found]
        after = [found[o] for o in range(ordinal + 1, ordinal + span + 1) if o in found]
        return before, after

    # ---------- status ----------

    def documents(self, principal=None) -> list[dict]:
        """Indexed files the principal may read (all of them when principal is None), for the picker."""
        out = []
        for path, size, mtime, chunks, indexed_at, acl in self.store.documents():
            root = self._root_of(path)
            if root is None or (principal is not None and not principal.can_read(acl)):
                continue
            out.append({"path": path, "name": Path(path).name, "size": size, "mtime": mtime, "chunks": chunks,
                        "indexed_at": indexed_at, "folder": root.name, "acl": acl,
                        "uploaded": bool(self.upload_dir and _is_under(path, str(self.upload_dir)))})
        return out

    def acl_filter(self, principal) -> list[str] | None:
        """The `acl` argument for search() for this principal (None = no filter)."""
        return self.policy.allowed_labels(principal, self.store.labels()) if principal is not None else None

    def can_read(self, principal, path: str) -> bool:
        """For tools that open a path directly: the indexed label if known, else the policy's."""
        if principal is None or principal.admin or not self.policy.enabled:
            return True
        return principal.can_read(self.store.acl_of(path) or self.policy.label(path))

    def _relabel_in_place(self, path: str, label: str):
        """Change a file's access label on its existing chunks: no re-chunking, never invisible."""
        total = next((row[3] for row in self.store.documents() if row[0] == path), 0)
        prefix = hashlib.sha1(path.encode()).hexdigest()[:20]
        ids = [f"{prefix}:{i}" for i in range(total)]
        for i in range(0, len(ids), 2000):
            part = ids[i : i + 2000]
            got = self.col.get(ids=part, include=["metadatas"])
            if got["ids"]:
                self.col.update(ids=got["ids"], metadatas=[{**m, "acl": label} for m in got["metadatas"]])
        self.store.set_acl(path, label)
        self._event("relabelled", path, label)

    def relabel(self) -> int:
        """Re-stamp files whose access rules changed. Returns how many were re-written."""
        n = 0
        for path in self.store.paths():
            if self.store.acl_of(path) != self.policy.label(path):
                n += self.index_file(Path(path), force=True) in ("relabelled", "updated")
        return n

    def chunks(self, path: str, limit: int = 400) -> list[dict]:
        """All chunks of one file in order (for the source viewer)."""
        total = next((row[3] for row in self.store.documents() if row[0] == path), 0)
        prefix = hashlib.sha1(path.encode()).hexdigest()[:20]
        res = self.col.get(ids=[f"{prefix}:{i}" for i in range(min(total, limit))], include=["documents", "metadatas"])
        rows = sorted(zip(res["documents"], res["metadatas"]), key=lambda r: r[1]["chunk"])
        return [{"chunk": m["chunk"], "heading": m.get("heading", ""), "text": doc} for doc, m in rows]

    def overview(self, path: str, n: int) -> list[dict]:
        """Up to n chunks spread evenly over one file (always its start and end), in order.
        Used for "summarize this document", where a search for the question words finds nothing useful."""
        total = next((row[3] for row in self.store.documents() if row[0] == path), 0)
        if not total:
            return []
        n = max(1, min(n, total))
        picks = sorted({round(i * (total - 1) / (n - 1)) for i in range(n)}) if n > 1 else [0]
        prefix = hashlib.sha1(path.encode()).hexdigest()[:20]
        res = self.col.get(ids=[f"{prefix}:{i}" for i in picks], include=["documents", "metadatas"])
        rows = sorted(zip(res["ids"], res["documents"], res["metadatas"]), key=lambda r: r[2]["chunk"])
        return [{"id": i, "text": doc, "source": m["source"], "name": m["name"], "heading": m.get("heading", ""),
                 "chunk": m["chunk"], "score": 0.0, "query": "", "overview": True} for i, doc, m in rows]

    def _event(self, action: str, path: str, detail: str = ""):
        self.events.appendleft({"time": time.time(), "action": action, "path": path, "detail": detail})
        if action in ("added", "updated", "removed", "relabelled"):
            self.generation += 1
        if action in ("added", "updated", "removed"):
            for listener in self.listeners:
                try:
                    listener(action, path)
                except Exception as e:  # a listener must never break indexing
                    log.warning("index listener failed for %s: %s", path, e)

    def status(self, principal=None) -> dict:
        docs = self.documents(principal)
        files, chunks = (self.store.totals() if principal is None or principal.admin
                         else (len(docs), sum(d["chunks"] for d in docs)))
        readable = {d["path"] for d in docs}
        exts = sorted({Path(p).suffix.lower() for p in readable})
        paths = [str(p) for p in self.cfg.paths
                 if principal is None or principal.admin or any(_is_under(d, str(p)) for d in readable)]
        events = [e for e in self.events if principal is None or principal.admin or e["path"] in readable]
        return {
            "files": files,
            "chunks": chunks,
            "busy": self.busy,
            "last_sync": self.last_sync,
            "paths": paths,
            "extensions": exts,
            "mode": self.cfg.retrieval_mode if self.store.fts else "dense",
            "reranker": bool(self.reranker and self.reranker.enabled),
            "ocr": bool(self.ocr and self.ocr.enabled),
            "media": self.media.status() if self.media is not None else None,
            "events": events[:15],
        }
