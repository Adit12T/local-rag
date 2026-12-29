"""Default vector store: chunks and vectors in one SQLite file, searched exactly with NumPy.

Same calls as `PgVectorCollection` (add, update, delete, count, query, get, reset). The normalised
vectors are kept in memory, so memory use is about chunks x dimensions x 4 bytes (100,000 chunks of
768 dimensions: about 300 MB). For much larger or shared installs use `vector_store: pgvector`.
"""
import json
import sqlite3
import threading
from pathlib import Path

import numpy as np

COLUMNS = ("source", "name", "heading", "chunk", "root", "ext", "mtime", "acl")
FILTERS = ("root", "ext", "source", "acl")


class SqliteVectors:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.RLock()
        with self.lock, self.db:
            # AUTOINCREMENT: a row number is never reused, so new rows are always above the highest cached one.
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS vectors (n INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE,"
                " source TEXT NOT NULL, name TEXT, heading TEXT NOT NULL DEFAULT '', chunk INTEGER NOT NULL,"
                " root TEXT, ext TEXT, mtime REAL, acl TEXT NOT NULL DEFAULT 'all', document TEXT NOT NULL,"
                " embedding BLOB NOT NULL)")
            self.db.execute("CREATE INDEX IF NOT EXISTS vectors_source ON vectors (source)")
        self._forget()

    # --- in-memory copy of the vectors -----------------------------------------------------------
    def _forget(self):
        self._rows = np.empty(0, dtype=np.int64)  # row numbers, ascending; _matrix has the same order
        self._matrix: np.ndarray | None = None
        self._stale = True
        self._version = None

    def _refresh(self):
        """Load rows added, and drop rows deleted, since the last search (also by another process)."""
        with self.db:
            self.db.execute("BEGIN")  # one snapshot for all reads below, whatever another process writes
            self._load_changes()

    def _load_changes(self):
        version = self.db.execute("PRAGMA data_version").fetchone()[0]
        if not self._stale and version == self._version:
            return
        live = np.fromiter((r[0] for r in self.db.execute("SELECT n FROM vectors ORDER BY n")), dtype=np.int64)
        if self._matrix is not None:
            keep = np.isin(self._rows, live, assume_unique=True)
            if not keep.all():
                self._rows, self._matrix = self._rows[keep], self._matrix[keep]
        last = int(self._rows[-1]) if len(self._rows) else 0
        fresh = live[live > last]
        if len(fresh):
            size = self.db.execute("SELECT length(embedding) FROM vectors WHERE n=?", (int(fresh[0]),)).fetchone()[0]
            block = np.empty((len(fresh), size // 4), dtype=np.float32)
            for i, (blob,) in enumerate(self.db.execute("SELECT embedding FROM vectors WHERE n>? ORDER BY n", (last,))):
                block[i] = np.frombuffer(blob, dtype="<f4")
            self._matrix = block if not len(self._rows) else np.concatenate([self._matrix, block])
            self._rows = np.concatenate([self._rows, fresh])
        self._stale, self._version = False, version

    # --- the calls used by Indexer ---------------------------------------------------------------
    def count(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]

    def add(self, ids, documents, embeddings, metadatas) -> None:
        if not ids:
            return
        vectors = _normalise(np.asarray(embeddings, dtype=np.float32))
        with self.lock, self.db:
            row = self.db.execute("SELECT length(embedding) FROM vectors LIMIT 1").fetchone()
            if row and row[0] != vectors.shape[1] * 4:
                raise ValueError(f"embedding has {vectors.shape[1]} dimensions, the index has {row[0] // 4}")
            self.db.executemany(
                f"INSERT OR REPLACE INTO vectors (id, {', '.join(COLUMNS)}, document, embedding)"
                f" VALUES (?{', ?' * len(COLUMNS)}, ?, ?)",
                [(i, m["source"], m.get("name"), m.get("heading", ""), m["chunk"], m.get("root"), m.get("ext"),
                  m.get("mtime"), m.get("acl", "all"), d, v.astype("<f4").tobytes())
                 for i, d, v, m in zip(ids, documents, vectors, metadatas)])
            self._stale = True

    def update(self, ids, metadatas) -> None:
        """Only the access label is ever updated in place (see Indexer._relabel_in_place)."""
        with self.lock, self.db:
            self.db.executemany("UPDATE vectors SET acl=? WHERE id=?",
                                [(m.get("acl", "all"), i) for i, m in zip(ids, metadatas)])

    def delete(self, where: dict) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM vectors WHERE source=?", (where["source"],))
            self._stale = True

    def query(self, query_embeddings, n_results: int, where: dict | None = None) -> dict:
        sql, params = _where(where)
        with self.lock:
            self._refresh()
            rows, matrix = self._rows, self._matrix
            if sql and len(rows):  # filter first, then rank: a filtered search still returns n results
                allowed = np.fromiter((r[0] for r in self.db.execute(f"SELECT n FROM vectors WHERE 1{sql}", params)),
                                      dtype=np.int64)
                keep = np.isin(rows, allowed)
                rows, matrix = rows[keep], matrix[keep]
            if not len(rows) or n_results < 1:
                return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
            distance = 1 - matrix @ _normalise(np.asarray(query_embeddings[:1], dtype=np.float32))[0]
            best = np.argsort(distance, kind="stable")[:n_results]
            wanted = [int(n) for n in rows[best]]
            found = {r[0]: r[1:] for r in self.db.execute(
                f"SELECT n, id, document, {', '.join(COLUMNS)} FROM vectors"
                " WHERE n IN (SELECT value FROM json_each(?))", (json.dumps(wanted),))}
        hits = [(found[n], float(d)) for n, d in zip(wanted, distance[best]) if n in found]
        return {"ids": [[r[0] for r, _ in hits]], "documents": [[r[1] for r, _ in hits]],
                "metadatas": [[dict(zip(COLUMNS, r[2:])) for r, _ in hits]], "distances": [[d for _, d in hits]]}

    def get(self, ids, include=None) -> dict:
        with self.lock:
            rows = self.db.execute(f"SELECT id, document, {', '.join(COLUMNS)} FROM vectors"
                                   " WHERE id IN (SELECT value FROM json_each(?))", (json.dumps(list(ids)),)).fetchall()
        return {"ids": [r[0] for r in rows], "documents": [r[1] for r in rows],
                "metadatas": [dict(zip(COLUMNS, r[2:])) for r in rows]}

    def reset(self) -> None:
        with self.lock:
            with self.db:
                self.db.execute("DELETE FROM vectors")
            self._forget()


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def _where(where: dict | None) -> tuple[str, list]:
    """The indexer's filters ({"root"|"ext"|"source"|"acl": {"$in": [...]}} and $and of those) -> SQL."""
    if not where:
        return "", []
    sql, params = "", []
    for cond in where.get("$and", [where]):
        (field, op), = cond.items()
        if field not in FILTERS or set(op) != {"$in"}:
            raise ValueError(f"unsupported filter {cond}")
        sql += f" AND {field} IN (SELECT value FROM json_each(?))"
        params.append(json.dumps(list(op["$in"])))
    return sql, params
