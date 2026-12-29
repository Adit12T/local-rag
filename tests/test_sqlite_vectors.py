"""The default vector store (SQLite + NumPy), and moving to it from an older Chroma install."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import load_config  # noqa: E402
from rag.index import Indexer  # noqa: E402
from rag.sqlite_vectors import SqliteVectors  # noqa: E402


def meta(source, chunk, ext=".md", acl="all"):
    return {"source": source, "name": Path(source).name, "heading": "", "chunk": chunk, "root": "/docs", "ext": ext,
            "mtime": 1.0, "acl": acl}


def fill(col):
    col.add(ids=["a:0", "a:1", "b:0"], documents=["alpha", "alpha two", "beta"],
            embeddings=[[2, 0, 0], [0.9, 0.1, 0], [0, 1, 0]],
            metadatas=[meta("/docs/a.md", 0), meta("/docs/a.md", 1), meta("/docs/b.py", 0, ".py", "hr")])


def ids(col, vector=(1, 0, 0), n=5, where=None):
    return col.query([list(vector)], n, where=where)["ids"][0]


def test_round_trip(tmp_path):
    col = SqliteVectors(tmp_path / "v.sqlite")
    assert col.count() == 0 and ids(col) == []
    fill(col)
    res = col.query([[1, 0, 0]], 2)
    assert res["ids"] == [["a:0", "a:1"]] and res["documents"] == [["alpha", "alpha two"]]
    assert res["distances"][0][0] == pytest.approx(0, abs=1e-6)  # cosine: length does not matter
    assert res["metadatas"][0][0] == meta("/docs/a.md", 0)
    got = col.get(ids=["a:1", "missing"])
    assert got["ids"] == ["a:1"] and got["documents"] == ["alpha two"]

    fill(col)  # same ids: replaced, not duplicated
    assert col.count() == 3 and ids(col) == ["a:0", "a:1", "b:0"]
    col.delete(where={"source": "/docs/a.md"})
    assert ids(col) == ["b:0"]
    fill(col)
    assert ids(SqliteVectors(tmp_path / "v.sqlite")) == ["a:0", "a:1", "b:0"]  # survives a restart
    col.reset()
    assert col.count() == 0 and ids(col) == []


def test_filters_apply_before_ranking(tmp_path):
    col = SqliteVectors(tmp_path / "v.sqlite")
    fill(col)
    assert ids(col, n=1, where={"ext": {"$in": [".py"]}}) == ["b:0"]  # the worst match, still found with n=1
    assert ids(col, where={"$and": [{"root": {"$in": ["/docs"]}}, {"acl": {"$in": ["all"]}}]}) == ["a:0", "a:1"]
    assert ids(col, where={"source": {"$in": ["/nowhere"]}}) == []
    many = [f"/x/{i}" for i in range(50_000)] + ["/docs/b.py"]  # more values than SQLite has parameters
    assert ids(col, where={"source": {"$in": many}}) == ["b:0"]
    col.update(ids=["a:0"], metadatas=[meta("/docs/a.md", 0, acl="hr")])  # tightened: gone at once
    assert ids(col, where={"acl": {"$in": ["all"]}}) == ["a:1"]
    for bad in ({"document": {"$in": ["x"]}}, {"acl": {"$ne": "hr"}}):
        with pytest.raises(ValueError):
            ids(col, where=bad)


def test_sees_another_connections_changes(tmp_path):
    a, b = SqliteVectors(tmp_path / "v.sqlite"), SqliteVectors(tmp_path / "v.sqlite")
    fill(a)
    assert ids(b) == ["a:0", "a:1", "b:0"]
    a.delete(where={"source": "/docs/a.md"})
    assert ids(b) == ["b:0"]


def test_wrong_dimension_is_refused(tmp_path):
    col = SqliteVectors(tmp_path / "v.sqlite")
    fill(col)
    with pytest.raises(ValueError, match="dimensions"):
        col.add(ids=["c"], documents=["c"], embeddings=[[1, 0]], metadatas=[meta("/docs/c.md", 0)])
    assert col.count() == 3


def test_matches_brute_force_through_adds_and_deletes(tmp_path):
    rng = np.random.default_rng(0)
    col, kept = SqliteVectors(tmp_path / "v.sqlite"), {}
    for step in range(30):
        source = f"/docs/{int(rng.integers(8))}.md"
        col.delete(where={"source": source})
        kept = {k: v for k, v in kept.items() if not k.startswith(source)}
        vecs = rng.normal(size=(int(rng.integers(1, 9)), 16))
        new = {f"{source}:{i}": v for i, v in enumerate(vecs)}
        col.add(ids=list(new), documents=list(new), embeddings=[v.tolist() for v in vecs],
                metadatas=[meta(source, i) for i in range(len(vecs))])
        kept.update(new)
        q = rng.normal(size=16)
        cos = {k: v @ q / np.linalg.norm(v) / np.linalg.norm(q) for k, v in kept.items()}
        assert ids(col, q, 5) == sorted(cos, key=cos.get, reverse=True)[:5], step


class Embedder:
    signature = "test"

    def embed_documents(self, texts):
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


def test_old_chroma_install_is_reindexed(tmp_path, caplog):
    docs, data = tmp_path / "docs", tmp_path / "data"
    docs.mkdir()
    (docs / "a.md").write_text("# Kafka\n\nThe retention is seven days.\n")
    (data / "chroma").mkdir(parents=True)
    (tmp_path / "config.yaml").write_text(f"paths: ['{docs}']\ndata_dir: '{data}'\nvector_store: chroma\n")
    cfg = load_config(str(tmp_path / "config.yaml"))
    assert cfg.vector_store == "sqlite"  # the old setting still starts

    first = Indexer(cfg, Embedder())
    assert "chroma" in caplog.text  # tells the user the old folder can go
    assert first.sync()["added"] == 1
    # The manifest an older version leaves behind: files marked as indexed, no vectors in the new store.
    first.store.meta("signature", first.store.meta("signature").removesuffix("|vectors=sqlite"))
    first.col.reset()
    again = Indexer(cfg, Embedder())
    assert again.sync()["added"] == 1 and again.col.count() > 0
    assert Indexer(cfg, Embedder()).sync()["unchanged"] == 1  # and only once
    assert (data / "chroma").exists()  # nothing is deleted for the user
