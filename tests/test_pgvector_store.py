"""pgvector store. The pure tests always run; the database tests run when PGVECTOR_TEST_URL points at a
Postgres with the vector extension in the `extensions` schema (as on Supabase), for example:

    PGVECTOR_TEST_URL=postgresql://postgres:postgres@127.0.0.1:5432/postgres python -m pytest tests/test_pgvector_store.py -q
"""
import os
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.pgvector_store import PgVectorCollection, _vector, _where  # noqa: E402

URL = os.environ.get("PGVECTOR_TEST_URL")


def test_filters_translate_to_sql():
    assert _where(None) == ("", [])
    assert _where({"root": {"$in": ["/a"]}}) == (" and root = any(%s)", [["/a"]])
    sql, params = _where({"$and": [{"root": {"$in": ["/a"]}}, {"ext": {"$in": [".md", ".py"]}}]})
    assert sql == " and root = any(%s) and ext = any(%s)" and params == [["/a"], [".md", ".py"]]
    assert _where({"source": {"$in": ["/docs/a.md"]}}) == (" and source = any(%s)", [["/docs/a.md"]])
    with pytest.raises(ValueError):
        _where({"document": {"$in": ["x; drop table"]}})  # only the indexer's filters are accepted
    assert _vector([1, 0.5]) == "[1.0,0.5]"


def test_rejects_unsafe_table_prefix():
    with pytest.raises(ValueError):
        PgVectorCollection("unused", prefix="x; drop table y", connect=lambda: None)


def meta(source, chunk, root="/docs", ext=".md"):
    return {"source": source, "name": Path(source).name, "heading": "", "chunk": chunk, "root": root, "ext": ext,
            "mtime": 1.0}


@pytest.mark.skipif(not URL, reason="set PGVECTOR_TEST_URL to run against Postgres + pgvector")
def test_round_trip_against_postgres():
    import psycopg
    conn = psycopg.connect(URL, autocommit=True, prepare_threshold=None)
    shared = lambda: conn  # noqa: E731  (one connection: also works with single-connection test servers)
    ns = "test-" + uuid.uuid4().hex[:8]
    col = PgVectorCollection(URL, namespace=ns, connect=shared)
    try:
        assert col.count() == 0 and col.query([[1, 0, 0]], 3)["ids"] == [[]]
        col.add(ids=["a:0", "a:1", "b:0"], documents=["alpha", "alpha two", "beta"],
                embeddings=[[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0]],
                metadatas=[meta("/docs/a.md", 0), meta("/docs/a.md", 1), meta("/docs/b.py", 0, ext=".py")])
        assert col.count() == 3

        res = col.query([[1, 0, 0]], 2)
        assert res["ids"][0] == ["a:0", "a:1"]
        assert res["distances"][0][0] == pytest.approx(0, abs=1e-6)
        assert res["metadatas"][0][0]["source"] == "/docs/a.md" and res["metadatas"][0][0]["chunk"] == 0

        only_py = col.query([[1, 0, 0]], 5, where={"ext": {"$in": [".py"]}})
        assert only_py["ids"][0] == ["b:0"]
        selected = col.query([[1, 0, 0]], 5, where={"source": {"$in": ["/docs/b.py"]}})
        assert selected["ids"][0] == ["b:0"]  # document chat: only the selected files

        got = col.get(ids=["a:1", "missing"])
        assert got["ids"] == ["a:1"] and got["documents"] == ["alpha two"]

        # Another namespace sees nothing; a new handle finds the existing dimension again.
        assert PgVectorCollection(URL, namespace=ns + "-other", connect=shared).count() == 0
        assert PgVectorCollection(URL, namespace=ns, connect=shared).count() == 3

        col.delete(where={"source": "/docs/a.md"})
        assert col.count() == 1
        col.reset()
        assert col.count() == 0
    finally:
        col.reset()
        conn.close()
