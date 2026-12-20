"""Postgres + pgvector vector store (for example Supabase), as a drop-in for the Chroma collection.

Implements only what `Indexer` uses: add, delete(where source), count, query and get, plus reset.
Chunk tables are created on first use and sized to the embedding model (`rag_chunks_d768`,
`rag_chunks_d1536`, ...), because a pgvector index needs a fixed dimension. Several installs can
share one database: every row carries a `namespace`.

Row Level Security is enabled with no policies, so on Supabase the chunks are never readable through
the public Data API, only through the direct connection string this store uses.
"""
import json
import logging
import re

log = logging.getLogger("rag.pgvector")

_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,40}$")
COLUMNS = ("source", "name", "heading", "chunk", "root", "ext", "mtime", "acl")
N = len(COLUMNS)
# Schema-qualified so it works whatever the connection's search_path is (Supabase keeps pgvector in `extensions`).
COSINE = "operator(extensions.<=>)"


class PgVectorCollection:
    def __init__(self, url: str, namespace: str = "default", prefix: str = "rag_chunks", connect=None):
        if not _NAME.match(prefix):
            raise ValueError(f"invalid table prefix {prefix!r}")
        if connect is None:
            import psycopg  # optional dependency: pip install -r requirements-pgvector.txt
            # prepare_threshold=None: works through PgBouncer / Supabase's transaction pooler too
            connect = lambda: psycopg.connect(url, autocommit=True, prepare_threshold=None)  # noqa: E731
        self.conn = connect()
        self.namespace = namespace
        self.prefix = prefix
        self.dim: int | None = self._existing_dim()

    # --- schema ----------------------------------------------------------------------------------
    def _table(self, dim: int) -> str:
        return f"{self.prefix}_d{int(dim)}"

    def _sql(self, sql: str, params=()) -> list[tuple]:
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall() if cur.description else []

    def _existing_dim(self) -> int | None:
        rows = self._sql("select table_name from information_schema.tables "
                         "where table_schema = 'public' and table_name like %s", (self.prefix + "\\_d%",))
        for (name,) in rows:
            dim = int(name.rsplit("_d", 1)[1])
            if self._sql(f"select 1 from public.{self._table(dim)} where namespace = %s limit 1", (self.namespace,)):
                return dim
        return None

    def _ensure(self, dim: int) -> str:
        table = self._table(dim)
        if self.dim != dim:
            self._sql(f"""
                create table if not exists public.{table} (
                  namespace text not null, id text not null,
                  source text not null, name text, heading text not null default '', chunk integer not null,
                  root text, ext text, mtime double precision, document text not null,
                  embedding extensions.vector({int(dim)}) not null,
                  primary key (namespace, id))""")
            self._sql(f"alter table public.{table} add column if not exists acl text not null default 'all'")
            self._sql(f"alter table public.{table} enable row level security")
            self._sql(f"create index if not exists {table}_source_idx on public.{table} (namespace, source)")
            self._sql(f"create index if not exists {table}_embedding_idx on public.{table} "
                      "using hnsw (embedding extensions.vector_cosine_ops)")
            self.dim = dim
        return table

    # --- the Chroma-shaped API used by Indexer ---------------------------------------------------
    def count(self) -> int:
        if self.dim is None:
            return 0
        return self._sql(f"select count(*) from public.{self._table(self.dim)} where namespace = %s",
                         (self.namespace,))[0][0]

    def add(self, ids, documents, embeddings, metadatas) -> None:
        if not ids:
            return
        table = self._ensure(len(embeddings[0]))
        rows = [(self.namespace, i, m["source"], m.get("name"), m.get("heading", ""), m["chunk"], m.get("root"),
                 m.get("ext"), m.get("mtime"), m.get("acl", "all"), d, _vector(e))
                for i, d, e, m in zip(ids, documents, embeddings, metadatas)]
        with self.conn.cursor() as cur:
            cur.executemany(
                f"insert into public.{table} (namespace, id, {', '.join(COLUMNS)}, document, embedding) "
                f"values (%s, %s, {', '.join(['%s'] * N)}, %s, %s::extensions.vector) "
                "on conflict (namespace, id) do update set document = excluded.document, "
                "embedding = excluded.embedding, heading = excluded.heading, mtime = excluded.mtime, "
                "acl = excluded.acl", rows)

    def update(self, ids, metadatas) -> None:
        """Only the access label is ever updated in place (see Indexer._relabel_in_place)."""
        if self.dim is None or not ids:
            return
        with self.conn.cursor() as cur:
            cur.executemany(f"update public.{self._table(self.dim)} set acl = %s where namespace = %s and id = %s",
                            [(m.get("acl", "all"), self.namespace, i) for i, m in zip(ids, metadatas)])

    def delete(self, where: dict) -> None:
        if self.dim is not None:
            self._sql(f"delete from public.{self._table(self.dim)} where namespace = %s and source = %s",
                      (self.namespace, where["source"]))

    def query(self, query_embeddings, n_results: int, where: dict | None = None) -> dict:
        empty = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        if self.dim is None:
            return empty
        filters, params = _where(where)
        vector = _vector(query_embeddings[0])
        rows = self._sql(
            f"select id, document, {', '.join(COLUMNS)}, embedding {COSINE} %s::extensions.vector as distance "
            f"from public.{self._table(self.dim)} where namespace = %s{filters} "
            f"order by embedding {COSINE} %s::extensions.vector limit %s",
            (vector, self.namespace, *params, vector, int(n_results)))
        return {"ids": [[r[0] for r in rows]], "documents": [[r[1] for r in rows]],
                "metadatas": [[dict(zip(COLUMNS, r[2:2 + N])) for r in rows]],
                "distances": [[float(r[2 + N]) for r in rows]]}

    def get(self, ids, include=None) -> dict:
        if self.dim is None or not ids:
            return {"ids": [], "documents": [], "metadatas": []}
        rows = self._sql(f"select id, document, {', '.join(COLUMNS)} from public.{self._table(self.dim)} "
                         "where namespace = %s and id = any(%s)", (self.namespace, list(ids)))
        return {"ids": [r[0] for r in rows], "documents": [r[1] for r in rows],
                "metadatas": [dict(zip(COLUMNS, r[2:])) for r in rows]}

    def reset(self) -> None:
        """Removes this namespace's chunks from every dimension (used when index settings change)."""
        for (name,) in self._sql("select table_name from information_schema.tables "
                                 "where table_schema = 'public' and table_name like %s", (self.prefix + "\\_d%",)):
            self._sql(f"delete from public.{name} where namespace = %s", (self.namespace,))
        self.dim = None


def _vector(values) -> str:
    return json.dumps([float(v) for v in values], separators=(",", ":"))


def _where(where: dict | None) -> tuple[str, list]:
    """Chroma filters as used by Indexer ({"root"|"ext"|"source": {"$in": [...]}} and $and of those) -> SQL."""
    if not where:
        return "", []
    conds = where.get("$and", [where])
    sql, params = "", []
    for cond in conds:
        (field, op), = cond.items()
        if field not in ("root", "ext", "source", "acl") or set(op) != {"$in"}:
            raise ValueError(f"unsupported filter {cond}")
        sql += f" and {field} = any(%s)"
        params.append(list(op["$in"]))
    return sql, params
