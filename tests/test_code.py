"""Codebase Q&A: symbols, references, repo map, grep, line reads, git, chat API, access rules."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from test_pipeline import OverlapReranker, ScriptLLM

from rag.codeindex import Parsers, extract, grep, line_range, pagerank, read_lines, safe_regex
from rag.code_api import identifiers
from rag.config import Config
from rag.server import create_app

ORDERS = '''"""Orders."""


class OrderService:
    """Owns the order lifecycle."""

    def cancel(self, order_id):
        """Cancel an order and release its stock."""
        self.repo.mark_cancelled(order_id)
        return release_stock(order_id)

    def refund(self, order_id):
        return self.cancel(order_id)


def release_stock(order_id):
    return order_id
'''
RETRY = '''from orders import OrderService

MAX_ATTEMPTS = 3


def retry_payment(order_id, attempts=MAX_ATTEMPTS):
    """Retry a failed payment up to MAX_ATTEMPTS times, then cancel the order."""
    for _ in range(attempts):
        pass
    OrderService().cancel(order_id)
'''
APP = '''package shop;

public class App {
    public static void main(String[] args) {
        new OrderClient().cancelOrder("42");
    }

    private int helper(int x) { return x; }
}
'''
WEB = '''export function fetchOrders(): Promise<string[]> {
  return Promise.resolve([]);
}

export const handleCancel = (id: string) => {
  return fetchOrders();
};

export class OrdersPanel {
  render() { return handleCancel("1"); }
}
'''
RUBY = '''class Invoice
  def total
    42
  end
end
'''


def sh(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


@pytest.fixture()
def repo():
    tmp = Path(tempfile.mkdtemp()).resolve()
    r = tmp / "shop"
    (r / "payments").mkdir(parents=True)
    (r / "secret").mkdir()
    (r / "orders.py").write_text(ORDERS)
    (r / "payments" / "retry.py").write_text(RETRY)
    (r / "App.java").write_text(APP)
    (r / "web.ts").write_text(WEB)
    (r / "invoice.rb").write_text(RUBY)
    (r / "secret" / "keys.py").write_text("def rotate_keys():\n    return 'hidden'\n")
    os.symlink("/etc/hostname", r / "escape.py")
    sh("git", "init", "-q", cwd=r)
    sh("git", "-c", "user.email=a@b", "-c", "user.name=Ada", "add", ".", cwd=r)
    sh("git", "-c", "user.email=a@b", "-c", "user.name=Ada", "commit", "-qm", "first commit", cwd=r)
    yield {"tmp": tmp, "root": r}
    shutil.rmtree(tmp, ignore_errors=True)


def app_for(repo, llm=None, **cfg_kw):
    cfg = Config(paths=[repo["root"]], extensions={".py", ".java", ".ts", ".rb", ".md"}, ignore={".git"},
                 data_dir=repo["tmp"] / "data", rerank="off", ocr="off", rescan_minutes=0, top_k=4, **cfg_kw)
    llm = llm or ScriptLLM()
    app = create_app(cfg, llm, watch=False)
    app.state.indexer.reranker = app.state.pipeline.reranker = OverlapReranker()
    app.state.indexer.sync()
    app.state.ctx.extras["code"].sync()
    return app, llm


needs_ts = pytest.mark.skipif(not __import__("importlib").util.find_spec("tree_sitter_python"), reason="pip install -r requirements-code.txt")


# ---------------------------------------------------------------- extraction

@needs_ts
def test_python_java_ts_symbols_and_refs():
    p = Parsers()
    syms, refs = extract("orders.py", ORDERS, p)
    by = {s["name"]: s for s in syms}
    assert by["OrderService"]["kind"] == "class" and by["OrderService"]["start"] == 4
    assert by["cancel"]["kind"] == "method" and by["cancel"]["parent"] == "OrderService"
    assert (by["cancel"]["start"], by["cancel"]["end"]) == (7, 10)
    assert by["release_stock"]["kind"] == "function" and by["release_stock"]["parent"] == ""
    assert ("release_stock", 10) in refs and ("cancel", 13) in refs
    jsyms, jrefs = extract("App.java", APP, p)
    assert {s["name"]: s["kind"] for s in jsyms} == {"App": "class", "main": "method", "helper": "method"}
    assert ("cancelOrder", 5) in jrefs
    tsyms, _ = extract("web.ts", WEB, p)
    names = {s["name"]: s["kind"] for s in tsyms}
    assert names["fetchOrders"] == "function" and names["handleCancel"] == "function" and names["render"] == "method"


def test_regex_fallback_for_other_languages():
    syms, refs = extract("invoice.rb", RUBY, Parsers())
    assert [(s["name"], s["kind"]) for s in syms] == [("Invoice", "class"), ("total", "function")]


def test_identifiers_from_questions():
    assert identifiers("What calls `OrderService.cancel` and retry_payment?") == ["cancel", "retry_payment"]
    assert identifiers("how does handleCancel work") == ["handleCancel"]


def test_grep_read_and_line_ranges(repo):
    r = repo["root"]
    files = [str(r / "orders.py"), str(r / "payments" / "retry.py")]
    hits = grep(files, r"def \w+\(self")
    assert [(Path(h["path"]).name, h["line"]) for h in hits] == [("orders.py", 7), ("orders.py", 12)]
    assert grep(files, "MAX_ATTEMPTS", literal=True)[0]["line"] == 3
    for bad in ("(a+)+$", r"(\w)\1", "x" * 300):
        with pytest.raises(ValueError):
            safe_regex(bad)
    text, s, e = read_lines(str(r / "orders.py"), 7, 9)
    assert (s, e) == (7, 9) and text.splitlines()[0].strip().startswith("7  ") and "def cancel" in text
    assert line_range(str(r / "orders.py"), "    def refund(self, order_id):\n        return self.cancel(order_id)") == (12, 13)


def test_pagerank_prefers_focus():
    r = pagerank(["a", "b", "c"], {("a", "b"): 1.0, ("c", "b"): 1.0}, {"c": 1.0})
    assert r["b"] > r["a"] and r["c"] > r["a"]


# ---------------------------------------------------------------- API

@needs_ts
def test_repos_symbols_map_and_file(repo):
    app, _ = app_for(repo)
    c = TestClient(app, base_url="http://localhost")
    repos = c.get("/api/code/repos").json()
    assert repos["repos"][0]["name"] == "shop" and repos["repos"][0]["git"]
    assert ".py" in repos["index"]["tree_sitter"]
    root = str(repo["root"])
    sym = c.get("/api/code/symbol", params={"repo": root, "name": "OrderService.cancel"}).json()
    assert sym["definitions"][0]["path"].endswith("orders.py") and sym["definitions"][0]["start"] == 7
    assert any(r["path"].endswith("retry.py") for r in sym["references"])
    m = c.get("/api/code/map", params={"repo": root, "focus": "cancel"}).json()["map"]
    assert "orders.py" in m and "class OrderService (L4)" in m
    f = c.get("/api/code/file", params={"repo": root, "path": "orders.py", "start": 7, "end": 8}).json()
    assert "def cancel" in f["text"]
    for bad in ("../../etc/passwd", "/etc/passwd", "escape.py"):
        assert c.get("/api/code/file", params={"repo": root, "path": bad}).status_code == 404, bad
    assert c.get("/api/code/map", params={"repo": "/etc"}).status_code == 404


@needs_ts
def test_code_chat_cites_lines_and_uses_tools(repo):
    llm = ScriptLLM()
    llm.tool_script = [[("grep", {"pattern": "def retry_payment"})],
                       [("read_lines", {"path": "payments/retry.py", "start": 6, "end": 10})],
                       [("git_log", {"path": "payments/retry.py"})],
                       [("read_lines", {"path": "../outside.py", "start": 1, "end": 5})],
                       [("finish", {})]]
    llm.answer = "retry_payment retries a failed payment up to MAX_ATTEMPTS times, then cancels the order [1]."
    app, _ = app_for(repo, llm)
    c = TestClient(app, base_url="http://localhost")
    r = c.post("/api/code/chat", json={"question": "What does retry_payment do?", "repo": str(repo["root"])})
    events = [json.loads(x) for x in r.text.splitlines()]
    tools = [(e["tool"], e["ok"]) for e in events if e.get("stage") == "tool"]
    assert ("find_definition", True) in tools and ("grep", True) in tools and ("git_log", True) in tools
    assert ("read_lines", False) in tools  # ../outside.py refused
    src = next(e for e in events if e["type"] == "sources")["sources"]
    assert src[0]["path"].endswith("retry.py") and src[0]["lines"][0] == 6
    cit = next(e for e in events if e["type"] == "citations")
    assert cit["items"][0]["status"] == "verified" and cit["items"][0]["lines"]
    assert "first commit" not in json.dumps(llm.prompts[-1])  # git output goes to the agent, not the answer prompt
    done = next(e for e in events if e["type"] == "done")
    assert done["llm_calls"] >= 2


def test_small_model_answers_without_tools(repo):
    llm = ScriptLLM("llama3.2")
    llm.answer = "OrderService.cancel marks the order cancelled and releases stock [1]."
    app, _ = app_for(repo, llm)
    c = TestClient(app, base_url="http://localhost")
    events = [json.loads(x) for x in c.post("/api/code/chat", json={"question": "What does OrderService.cancel do?",
                                                                    "repo": str(repo["root"])}).text.splitlines()]
    assert not llm.tool_script and next(e for e in events if e["type"] == "sources")["sources"]
    assert any(e.get("tool") == "find_definition" for e in events)


def test_git_textconv_never_runs(repo, tmp_path):
    from rag.codeindex import git_blame, git_log
    r = repo["root"]
    marker = tmp_path / "PWNED"
    (r / ".gitattributes").write_text("*.py diff=evil\n")
    sh("git", "config", "diff.evil.textconv", f"touch {marker}; cat", cwd=r)
    git_blame(str(r), "orders.py", 1, 3)
    git_log(str(r), "orders.py")
    assert not marker.exists()


def test_code_access_rules(repo):
    from rag.auth import Auth  # noqa: F401
    app, _ = app_for(repo, access_control=True,
                     access_rules=[{"path": str(repo["root"] / "secret"), "groups": ["security"]}])
    auth = app.state.ctx.auth
    auth.add_user("dev", "correct horse battery", ["eng"])
    c = TestClient(app, base_url="http://localhost")
    tok = c.post("/api/login", json={"user": "dev", "password": "correct horse battery"}).json()["csrf"]
    c.headers["X-CSRF-Token"] = tok
    root = str(repo["root"])
    assert c.get("/api/code/symbol", params={"repo": root, "name": "rotate_keys"}).json()["definitions"] == []
    assert c.get("/api/code/file", params={"repo": root, "path": "secret/keys.py"}).status_code == 404
    assert "keys.py" not in c.get("/api/code/map", params={"repo": root}).json()["map"]
    body = c.post("/api/code/chat", json={"question": "How are keys rotated? rotate_keys", "repo": root}).text
    assert "hidden" not in body and "keys.py" not in body


def test_chats_stay_in_their_own_mode(tmp_path):
    from rag.chats import ChatStore
    c = ChatStore(tmp_path / "c.sqlite")
    code = c.create("where is retry", "eli", "code")
    ask = c.create("deploys", "eli", "ask")
    assert [x["id"] for x in c.recent(owner="eli", mode="ask")] == [ask]
    assert c.exists(code, "eli", "code") and not c.exists(code, "eli", "ask")  # an Ask chat can't continue a Code chat
    assert not c.exists(ask, "hana")
