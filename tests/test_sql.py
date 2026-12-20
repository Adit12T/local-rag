"""Text-to-SQL: validation, read-only connections, timeouts, self-correction, charts, API, access rules."""
import json
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from test_pipeline import OverlapReranker, ScriptLLM

from rag.config import Config
from rag.server import create_app
from rag.sql import (DuckSource, ExampleStore, SqliteSource, SqlRefused, ask, chart_for, link_schema, open_source,
                     validate)

PG_URL = os.environ.get("RAG_TEST_PG_URL", "postgresql+psycopg://ragtest:ragtest-pw@localhost/ragshop")
T = {"orders", "customers"}


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("dialect", ["sqlite", "postgres", "mysql", "duckdb", "tsql"])
def test_select_gets_a_limit(dialect):
    out = validate("SELECT name FROM customers", dialect, T)
    assert ("TOP 200" in out) if dialect == "tsql" else ("LIMIT 200" in out)
    kept = validate("SELECT name FROM customers ORDER BY name LIMIT 5", "sqlite", T)
    assert kept.endswith("LIMIT 5")
    lowered = validate("SELECT name FROM customers LIMIT 999999", "sqlite", T, limit=50)
    assert lowered.endswith("LIMIT 50")
    union = validate("SELECT name FROM customers UNION SELECT region FROM customers", "sqlite", T)
    assert union.startswith("SELECT * FROM (") and union.endswith("LIMIT 200")
    cte = validate("WITH big AS (SELECT * FROM orders WHERE amount > 100) SELECT COUNT(*) FROM big", "postgres", T)
    assert "LIMIT 200" in cte


@pytest.mark.parametrize("sql,dialect", [
    ("DELETE FROM orders", "sqlite"),
    ("UPDATE orders SET amount = 0", "postgres"),
    ("INSERT INTO orders VALUES (1)", "mysql"),
    ("DROP TABLE orders", "sqlite"),
    ("CREATE TABLE x AS SELECT * FROM orders", "postgres"),
    ("SELECT 1; DROP TABLE orders", "sqlite"),
    ("SELECT * INTO backup FROM orders", "postgres"),
    ("SELECT * FROM orders FOR UPDATE", "postgres"),
    ("WITH gone AS (DELETE FROM orders RETURNING *) SELECT * FROM gone", "postgres"),
    ("SELECT pg_read_file('/etc/passwd')", "postgres"),
    ("SELECT pg_sleep(100)", "postgres"),
    ("SELECT * FROM read_csv('/etc/passwd')", "duckdb"),
    ("SELECT load_extension('evil.so')", "sqlite"),
    ("SELECT * FROM OPENROWSET('SQLNCLI', 'x', 'select 1')", "tsql"),
    ("EXEC xp_cmdshell 'dir'", "tsql"),
    ("SELECT * FROM information_schema.tables", "postgres"),
    ("SELECT * FROM sqlite_master", "sqlite"),
    ("SELECT * FROM salaries", "sqlite"),
    ("PRAGMA writable_schema = 1", "sqlite"),
    ("ATTACH DATABASE '/tmp/x.db' AS x", "sqlite"),
    ("COPY orders TO '/tmp/out.csv'", "postgres"),
    ("SET search_path = evil", "postgres"),
    ("SELECT * FROM orders INTO OUTFILE '/tmp/x'", "mysql"),
    ("", "sqlite"),
])
def test_refused(sql, dialect):
    with pytest.raises(SqlRefused):
        validate(sql, dialect, T)


def test_hidden_columns():
    hidden = {"customers": {"email"}}
    assert validate("SELECT name FROM customers", "sqlite", T, hidden)
    for bad in ("SELECT email FROM customers", "SELECT c.email FROM customers c", "SELECT * FROM customers",
                "SELECT c.* FROM customers c"):
        with pytest.raises(SqlRefused):
            validate(bad, "sqlite", T, hidden)
    assert validate("SELECT * FROM orders", "sqlite", T, hidden)  # other tables are fine


# ---------------------------------------------------------------- sources

@pytest.fixture()
def shop(tmp_path):
    db = tmp_path / "shop.db"
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, region TEXT, email TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), amount REAL, created TEXT);
        INSERT INTO customers VALUES (1,'Acme','EMEA','a@acme.io'),(2,'Globex','APAC','g@globex.io'),(3,'Initech','Americas','i@x.io');
        INSERT INTO orders VALUES (1,1,120.5,'2026-01-05'),(2,1,80,'2026-02-10'),(3,2,300,'2026-02-11'),(4,3,50,'2026-03-01');
    """)
    con.commit()
    con.close()
    return db


def test_sqlite_is_read_only_even_without_the_validator(shop):
    s = SqliteSource({"name": "shop"}, str(shop))
    with pytest.raises(sqlite3.OperationalError):
        s.run("INSERT INTO customers VALUES (9,'x','y','z')")
    with pytest.raises(sqlite3.OperationalError):
        s.run("DELETE FROM orders")
    cols, rows = s.run("SELECT COUNT(*) FROM orders")
    assert rows == [[4]]
    t = {x["name"]: x for x in s.tables()}
    assert t["orders"]["fks"][0]["ref_table"] == "customers" and t["customers"]["rows"] == 3
    assert "Acme" in {s for c in t["customers"]["columns"] for s in c["samples"]}


def test_timeouts(shop):
    s = SqliteSource({"name": "shop", "timeout_s": 0.3}, str(shop))
    with pytest.raises(RuntimeError, match="longer than"):
        s.run("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n")
    d = DuckSource({"name": "x", "timeout_s": 0.3}, tables=[])
    with pytest.raises(RuntimeError, match="longer than"):
        d.run("SELECT COUNT(*) FROM range(10000000000) a")


def test_duckdb_cannot_reach_files_after_loading(tmp_path):
    csv = tmp_path / "sales.csv"
    csv.write_text("region,amount\nEMEA,10\nAPAC,30\n")
    s = open_source({"name": "sales", "csv": [str(csv)]})
    assert s.run("SELECT SUM(amount) FROM sales")[1] == [[40]]
    for bad in (f"SELECT * FROM read_csv('{csv}')", "SELECT * FROM read_text('/etc/passwd')",
                "SET enable_external_access = true", "COPY sales TO '/tmp/leak.csv'"):
        with pytest.raises(Exception):
            s.run(bad)
    assert not Path("/tmp/leak.csv").exists()


def test_document_tables_become_typed_sql_tables():
    d = DuckSource({"name": "documents"}, tables=[{"path": "/d/revenue.csv", "n": 1, "header": ["Region", "Revenue ($)"],
                                                   "rows": [["EMEA", "4,200"], ["APAC", "$3,100"]]}])
    t = d.tables()[0]
    assert t["name"] == "revenue_1" and [c["name"] for c in t["columns"]] == ["region", "revenue"]
    assert d.run("SELECT SUM(revenue) FROM revenue_1")[1] == [[7300.0]]


def _pg_ok():
    try:
        import psycopg  # noqa: F401
        s = open_source({"name": "pg", "url": PG_URL})
        s.run("SELECT 1")
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _pg_ok(), reason="no PostgreSQL test database (set RAG_TEST_PG_URL)")
def test_postgres_session_is_read_only_and_timed_out():
    s = open_source({"name": "pg", "url": PG_URL, "timeout_s": 0.5})
    assert s.dialect == "postgres"
    with pytest.raises(Exception, match="read-only"):
        s.run("INSERT INTO customers (name) VALUES ('evil')")  # the owner could write; the session cannot
    with pytest.raises(Exception, match="read-only"):
        s.run("UPDATE orders SET amount = 0")
    with pytest.raises(Exception, match="statement timeout|canceling"):
        s.run("SELECT pg_sleep(3)")
    cols, rows = s.run(validate("SELECT region, COUNT(*) AS n FROM customers GROUP BY region ORDER BY region",
                                "postgres", {"customers"}))
    assert cols == ["region", "n"] and len(rows) == 3
    t = {x["name"]: x for x in s.tables()}
    assert t["orders"]["fks"][0]["ref_table"] == "customers" and any(c["pk"] for c in t["customers"]["columns"])
    assert s.run("SELECT COUNT(*) FROM orders")[1] == [[4]]  # nothing was written


def test_mysql_and_sqlserver_dialects():
    pytest.importorskip("pymysql")  # optional driver (requirements-sql.txt)
    assert open_source({"name": "m", "url": "mysql+pymysql://u:p@127.0.0.1:1/db"}).dialect == "mysql"
    assert "TOP 10" in validate("SELECT name FROM customers", "tsql", T, limit=10)
    with pytest.raises(ValueError):
        open_source({"name": "x", "url": "oracle://nope"})


# ---------------------------------------------------------------- generation loop

class SqlLLM(ScriptLLM):
    def __init__(self, sqls):
        super().__init__()
        self.sqls, self.sql_prompts = list(sqls), []

    def chat_json(self, messages, schema):
        if set(schema.get("properties", {})) == {"sql", "explanation"}:
            self.sql_prompts.append(messages)
            return {"sql": self.sqls.pop(0), "explanation": ""}
        return super().chat_json(messages, schema)


def test_self_correction_loop(shop, tmp_path):
    s = SqliteSource({"name": "shop"}, str(shop))
    llm = SqlLLM(["DELETE FROM orders", "SELECT region, SUM(total) FROM orders GROUP BY region",
                  "SELECT c.region, SUM(o.amount) AS revenue FROM orders o JOIN customers c ON c.id = o.customer_id "
                  "GROUP BY c.region ORDER BY revenue DESC"])
    llm.answer = "APAC leads with 300."
    events = list(ask(s, llm, "Revenue by region, highest first", [], ExampleStore(tmp_path / "e.db")))
    sqls = [e for e in events if e["type"] == "sql"]
    assert [x["ok"] for x in sqls] == [False, False, True]
    assert "read-only" in sqls[0]["error"] and "no such column" in sqls[1]["error"]
    assert validate("SELECT COUNT(*) FROM customers", "sqlite", T, {"customers": {"email"}})
    assert "All tables:" in llm.sql_prompts[-1][-1]["content"]  # the repair prompt listed the real columns
    table = next(e for e in events if e["type"] == "table")
    assert table["rows"][0] == ["APAC", 300.0]
    assert next(e for e in events if e["type"] == "chart")["spec"]["type"] == "bar"
    res = events[-1]
    assert res["ok"] and res["llm_calls"] == 4 and "LIMIT 200" in res["sql"]


def test_empty_result_gets_one_sanity_check(shop):
    s = SqliteSource({"name": "shop"}, str(shop))
    llm = SqlLLM(["SELECT name FROM customers WHERE region = 'emea'", "SELECT name FROM customers WHERE region = 'EMEA'"])
    events = list(ask(s, llm, "Customers in emea", [], None))
    assert [e.get("rows") for e in events if e["type"] == "sql"] == [0, 1]
    assert "returned 0 rows" in llm.sql_prompts[-1][-1]["content"]


def test_untrusted_cells_and_failure_answer(shop):
    s = SqliteSource({"name": "shop"}, str(shop))
    llm = SqlLLM(["DELETE FROM x"] * 3)
    events = list(ask(s, llm, "wipe it", [], None))
    assert events[-1]["ok"] is False and "couldn't write a working query" in events[-1]["answer"]


def test_chart_and_schema_linking():
    assert chart_for(["month", "revenue"], [["2026-01", 10], ["2026-02", 12]])["type"] == "line"
    assert chart_for(["region", "revenue"], [["EMEA", 10], ["APAC", 12]])["type"] == "bar"
    assert chart_for(["a", "b"], [["x", "y"], ["z", "w"]]) is None
    tables = [{"name": "orders", "columns": [{"name": "amount", "type": ""}, {"name": "customer_id", "type": ""}],
               "fks": [{"column": "customer_id", "ref_table": "customers", "ref_column": "id"}]},
              {"name": "customers", "columns": [{"name": "region", "type": ""}], "fks": []},
              {"name": "audit_log", "columns": [{"name": "event", "type": ""}], "fks": []}]
    names = [t["name"] for t in link_schema(tables, "total order amount", k=1)]
    assert names == ["orders", "customers"]  # the FK hop brings customers along


# ---------------------------------------------------------------- API

@pytest.fixture()
def data_app(shop, tmp_path):
    docs = tmp_path / "docs"
    (docs / "finance").mkdir(parents=True)
    (docs / "finance" / "budget.csv").write_text("Team,Budget\nPlatform,1200\nPayments,800\n")
    (docs / "public.csv").write_text("Office,Desks\nBerlin,40\nAustin,25\n")
    def make(access=False):
        cfg = Config(paths=[docs], extensions={".csv"}, ignore=set(), data_dir=tmp_path / f"data{int(access)}",
                     rerank="off", ocr="off", rescan_minutes=0, access_control=access,
                     databases=[{"name": "shop", "url": f"sqlite:///{shop}", "groups": ["analysts"],
                                 "hidden_columns": ["customers.email"]}],
                     access_rules=[{"path": str(docs / "finance"), "groups": ["finance"]}] if access else [])
        llm = SqlLLM([])
        app = create_app(cfg, llm, watch=False)
        app.state.indexer.reranker = OverlapReranker()
        app.state.indexer.sync()
        return app, llm
    return make


def test_data_api(data_app):
    app, llm = data_app()
    c = TestClient(app, base_url="http://localhost")
    src = c.get("/api/data/sources").json()["sources"]
    assert [s["name"] for s in src] == ["shop", "documents"] and "url" not in json.dumps(src).replace('"url_env"', "")
    assert "sqlite" not in json.dumps(src) or src[0]["kind"] == "sqlite"
    schema = c.get("/api/data/schema", params={"name": "shop"}).json()
    cust = next(t for t in schema["tables"] if t["name"] == "customers")
    assert "email" not in [col["name"] for col in cust["columns"]]  # hidden column never shown
    llm.sqls = ["SELECT name, region FROM customers ORDER BY name"]
    events = [json.loads(x) for x in c.post("/api/data/ask", json={"source": "shop", "question": "list customers"}).text.splitlines()]
    assert next(e for e in events if e["type"] == "table")["rows"][0] == ["Acme", "EMEA"]
    assert "a@acme.io" not in json.dumps(llm.sql_prompts)  # nor its sample values
    r = c.post("/api/data/run", json={"source": "shop", "sql": "SELECT region, COUNT(*) AS n FROM customers GROUP BY region"}).json()
    assert r["total"] == 3 and r["chart"]["type"] == "bar"
    assert c.post("/api/data/run", json={"source": "shop", "sql": "DROP TABLE customers"}).status_code == 400
    assert c.post("/api/data/run", json={"source": "shop", "sql": "SELECT email FROM customers"}).status_code == 400
    docs = c.get("/api/data/schema", params={"name": "documents"}).json()
    assert {t["name"] for t in docs["tables"]} == {"budget_1", "public_1"}
    assert c.post("/api/data/run", json={"source": "documents", "sql": "SELECT SUM(budget) AS b FROM budget_1"}).json()["rows"] == [[2000.0]]
    # confirmed examples are offered to the model next time
    c.post("/api/data/examples", json={"source": "shop", "question": "how many customers per region",
                                       "sql": "SELECT region, COUNT(*) FROM customers GROUP BY region"})
    llm.sqls = ["SELECT region, COUNT(*) FROM customers GROUP BY region"]
    c.post("/api/data/ask", json={"source": "shop", "question": "customers per region count"})
    assert "confirmed correct" in llm.sql_prompts[-1][-1]["content"]


def test_data_access_rules(data_app):
    app, _ = data_app(access=True)
    auth = app.state.ctx.auth
    auth.add_user("ana", "correct horse battery", ["analysts"])
    auth.add_user("bob", "correct horse battery", [])
    def login(u):
        c = TestClient(app, base_url="http://localhost")
        c.headers["X-CSRF-Token"] = c.post("/api/login", json={"user": u, "password": "correct horse battery"}).json()["csrf"]
        return c
    ana, bob = login("ana"), login("bob")
    assert [s["name"] for s in ana.get("/api/data/sources").json()["sources"]] == ["shop", "documents"]
    assert [s["name"] for s in bob.get("/api/data/sources").json()["sources"]] == ["documents"]
    assert bob.post("/api/data/run", json={"source": "shop", "sql": "SELECT 1"}).status_code == 404
    tables = {t["name"] for t in bob.get("/api/data/schema", params={"name": "documents"}).json()["tables"]}
    assert tables == {"public_1"}  # the finance-only budget table is not even listed
    r = bob.post("/api/data/run", json={"source": "documents", "sql": "SELECT * FROM budget_1"})
    assert r.status_code == 400
    audit = [a["action"] for a in auth.audit_rows()]
    assert "sql.refused" in audit
