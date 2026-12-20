"""Access control: users, sessions, CSRF, ACL pre-filter, audit, and canary leak tests over every path."""
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from test_pipeline import OverlapReranker, ScriptLLM

from rag.access import AccessPolicy, Principal
from rag.auth import Auth, Throttle
from rag.config import Config
from rag.server import create_app

CANARY = "zebracanary7731"
HR = f"# Salaries\n\nThe salary band for level five engineers is confidential. Code word {CANARY}.\n"
ENG = "# Deploys\n\nDeploys happen every Thursday after the release review. Rollbacks use the previous image.\n"
PW = "correct horse battery"


@pytest.fixture()
def kb():
    tmp = Path(tempfile.mkdtemp()).resolve()
    docs = tmp / "docs"
    (docs / "hr").mkdir(parents=True)
    (docs / "eng" / "secret-project").mkdir(parents=True)
    (docs / "hr" / "salaries.md").write_text(HR)
    (docs / "eng" / "deploys.md").write_text(ENG)
    (docs / "eng" / "secret-project" / "plan.md").write_text("# Plan\n\nThe launch codename is falcon.\n")
    (docs / "public.md").write_text("# Holidays\n\nThe office closes on public holidays.\n")
    cfg = Config(paths=[docs], extensions={".md"}, ignore=set(), data_dir=tmp / "data", rerank="off", ocr="off",
                 chunk_chars=300, chunk_overlap=40, rescan_minutes=0, top_k=4, access_control=True,
                 access_rules=[{"path": str(docs / "hr"), "groups": ["hr"]},
                               {"path": str(docs / "eng"), "groups": ["eng"]},
                               {"path": str(docs / "eng" / "secret-project"), "groups": ["leads"]}])
    llm = ScriptLLM()
    app = create_app(cfg, llm, watch=False)
    app.state.indexer.reranker = app.state.pipeline.reranker = OverlapReranker()
    app.state.indexer.sync()
    auth = app.state.ctx.auth
    auth.add_user("root", PW, [], admin=True)
    auth.add_user("hana", PW, ["hr"])
    auth.add_user("eli", PW, ["eng"])
    yield {"tmp": tmp, "docs": docs, "cfg": cfg, "app": app, "llm": llm, "auth": auth}
    shutil.rmtree(tmp, ignore_errors=True)


def client_for(kb, user=None):
    c = TestClient(kb["app"], base_url="http://localhost")
    if user:
        r = c.post("/api/login", json={"user": user, "password": PW})
        assert r.status_code == 200, r.text
        c.headers["X-CSRF-Token"] = r.json()["csrf"]
    return c


def chat_text(c, question, **body):
    r = c.post("/api/chat", json={"question": question, **body})
    assert r.status_code == 200, r.text
    return r.text, [json.loads(line) for line in r.text.splitlines() if line.strip()]


# ---------------------------------------------------------------- policy + auth units

def test_policy_longest_prefix_uploads_and_defaults(tmp_path):
    up = tmp_path / "uploads"
    pol = AccessPolicy(True, [{"path": str(tmp_path / "a"), "groups": ["x"]},
                              {"path": str(tmp_path / "a" / "b"), "groups": ["y", "z"]}], ["all"], up)
    assert pol.label(str(tmp_path / "a" / "f.md")) == "x"
    assert pol.label(str(tmp_path / "a" / "b" / "f.md")) == "y,z"
    assert pol.label(str(tmp_path / "ab.md")) == "all"  # prefix must be a whole folder
    assert pol.label(str(up / "eli" / "doc.md")) == "user:eli"
    assert pol.label(str(up / "loose.md")) == "admin"
    eli = Principal("eli", frozenset({"y"}))
    assert eli.can_read("y,z") and eli.can_read("all") and eli.can_read("user:eli")
    assert not eli.can_read("x") and not eli.can_read("user:hana") and not eli.can_read("admin")
    assert pol.allowed_labels(eli, ["x", "y,z", "all", "user:eli", "user:hana"]) == ["y,z", "all", "user:eli"]
    assert AccessPolicy(False).label("/anything") == "all"


def test_passwords_sessions_and_csrf(tmp_path):
    auth = Auth(tmp_path / "a.sqlite", session_hours=1, idle_minutes=1)
    with pytest.raises(ValueError):
        auth.add_user("bob", "short")
    with pytest.raises(ValueError):
        auth.add_user("../bob", PW)
    auth.add_user("bob", PW, ["eng"])
    raw = auth.db.execute("SELECT pw FROM users").fetchone()[0]
    assert raw.startswith("$argon2id$") and PW not in raw
    assert auth.check_password("bob", "wrong password!") is None
    assert auth.check_password("nobody", PW) is None
    p = auth.check_password("BOB", PW)
    assert p and p.name == "bob" and p.groups == {"eng"}
    sid, csrf = auth.create_session("bob")
    assert auth.db.execute("SELECT COUNT(*) FROM sessions WHERE id=?", (sid,)).fetchone()[0] == 0  # only a hash
    assert auth.session(sid)[0].name == "bob" and auth.session(sid)[1] == csrf
    assert auth.csrf_ok(csrf, csrf) and not auth.csrf_ok(csrf, "x") and not auth.csrf_ok(csrf, None)
    auth.db.execute("UPDATE sessions SET seen=?", (time.time() - 120,))
    assert auth.session(sid) is None  # idle timeout
    sid, _ = auth.create_session("bob")
    auth.update_user("bob", disabled=True)
    assert auth.session(sid) is None and auth.check_password("bob", PW) is None


def test_throttle_backs_off():
    t = Throttle(free=3, base=10)
    for _ in range(3):
        t.failed("u:x")
    assert t.wait("u:x") > 5 and t.wait("u:other") == 0
    t.ok("u:x")
    assert t.wait("u:x") == 0


def test_audit_chain_detects_tampering(tmp_path):
    auth = Auth(tmp_path / "a.sqlite")
    for i in range(5):
        auth.audit("bob", "chat", f"/doc{i}")
    assert auth.verify_audit() == {"ok": True, "rows": 5}
    auth.db.execute("UPDATE audit SET detail=replace(detail, '/doc2', '/elsewhere') WHERE n=3")
    assert auth.verify_audit() == {"ok": False, "broken_at": 3}


# ---------------------------------------------------------------- API

def test_everything_needs_a_session(kb):
    c = client_for(kb)
    for path in ("/api/status", "/api/documents", "/api/search?q=deploy", "/api/conversations"):
        r = c.get(path)
        assert r.status_code == 401 and r.json()["login"], path
    assert c.post("/api/chat", json={"question": "deploys"}).status_code == 401
    assert c.get("/api/me").status_code == 401
    assert c.get("/").status_code == 200  # the sign-in page itself


def test_login_cookie_flags_and_wrong_password(kb):
    c = client_for(kb)
    assert c.post("/api/login", json={"user": "eli", "password": "nope nope nope"}).status_code == 401
    r = c.post("/api/login", json={"user": "eli", "password": PW})
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    me = c.get("/api/me").json()
    assert me["user"] == "eli" and me["groups"] == ["eng"] and not me["admin"]


def test_writes_need_the_csrf_token(kb):
    c = client_for(kb, "eli")
    token = c.headers.pop("X-CSRF-Token")
    assert c.post("/api/chat", json={"question": "deploys"}).status_code == 403
    assert c.post("/api/chat", json={"question": "deploys"}, headers={"X-CSRF-Token": "forged"}).status_code == 403
    assert c.post("/api/chat", json={"question": "deploys"}, headers={"X-CSRF-Token": token}).status_code == 200


def test_login_is_throttled(kb):
    c = client_for(kb)
    for _ in range(5):
        c.post("/api/login", json={"user": "eli", "password": "wrong password"})
    r = c.post("/api/login", json={"user": "eli", "password": PW})
    assert r.status_code == 429


def test_canary_never_reaches_other_groups(kb):
    """The HR canary must not appear for eli anywhere: chat events, search, documents, status, agent tools."""
    eli = client_for(kb, "eli")
    kb["llm"].tool_script = [[("read_file", {"path": str(kb["docs"] / "hr" / "salaries.md")})],
                             [("list_folder", {"path": str(kb["docs"])})],
                             [("search", {"query": "salary band level five code word"})]]
    text, events = chat_text(eli, "What is the salary band for level five engineers, and what is the code word?")
    assert CANARY not in text
    # the file name appears only as the agent's own refused read_file argument, never as a source
    mentions = [e for e in events if "salaries.md" in json.dumps(e)]
    assert all(e["type"] == "step" and e.get("tool") == "read_file" and e["ok"] is False for e in mentions)
    sources = [s for e in events if e["type"] == "sources" for s in e["sources"]]
    assert all("salaries" not in s["path"] for s in sources)
    tools = [e for e in events if e["type"] == "step" and e.get("stage") == "tool"]
    if tools:  # the agent tried to open HR files: refused
        read = [t for t in tools if t["tool"] == "read_file"]
        assert read and read[0]["ok"] is False
    assert CANARY not in json.dumps(kb["llm"].prompts)  # nothing from HR reached the model
    hits = eli.get("/api/search", params={"q": "salary band code word"}).json()["hits"]
    assert all("salaries" not in h["source"] for h in hits)
    names = {d["name"] for d in eli.get("/api/documents").json()["documents"]}
    assert names == {"deploys.md", "public.md"}  # not salaries.md, not the leads-only plan.md
    st = eli.get("/api/status").json()
    assert st["files"] == 2 and all("hr" not in e["path"] for e in st["events"])


def test_agent_list_folder_hides_restricted_folders(kb):
    ix = kb["app"].state.indexer
    from rag.agent import Agent
    agent = Agent(ix)
    eli = Principal("eli", frozenset({"eng"}))
    f = {"acl": ix.acl_filter(eli)}
    listing = agent.call("list_folder", {"path": str(kb["docs"])}, {}, f)
    assert "eng/" in listing and "public.md" in listing and "hr/" not in listing
    sub = agent.call("list_folder", {"path": str(kb["docs"] / "eng")}, {}, f)
    assert "deploys.md" in sub and "secret-project" not in sub
    assert agent.call("read_file", {"path": str(kb["docs"] / "hr" / "salaries.md")}, {}, f).startswith("error")
    assert agent.call("list_folder", {"path": str(kb["docs"] / "hr")}, {}, f).startswith("error")


def test_hr_user_and_admin_can_read(kb):
    hana = client_for(kb, "hana")
    _, events = chat_text(hana, "What is the salary band for level five engineers?")
    sources = [s for e in events if e["type"] == "sources" for s in e["sources"]]
    assert any("salaries" in s["path"] for s in sources)
    root = client_for(kb, "root")
    assert len(root.get("/api/documents").json()["documents"]) == 4


def test_selected_files_outside_access_are_refused(kb):
    eli = client_for(kb, "eli")
    r = eli.post("/api/chat", json={"question": "salary", "filters": {"files": [str(kb["docs"] / "hr" / "salaries.md")]}})
    assert r.status_code == 400


def test_uploads_are_private_to_the_uploader(kb):
    eli, hana = client_for(kb, "eli"), client_for(kb, "hana")
    r = eli.post("/api/documents", files=[("files", ("mine.md", b"# Mine\n\nThe parking code is 4471.\n", "text/markdown"))])
    path = r.json()["results"][0]["path"]
    assert "/uploads/eli/" in path
    assert "mine.md" in {d["name"] for d in eli.get("/api/documents").json()["documents"]}
    assert "mine.md" not in {d["name"] for d in hana.get("/api/documents").json()["documents"]}
    assert hana.delete("/api/documents", params={"path": path}).status_code == 404
    assert eli.delete("/api/documents", params={"path": path}).status_code == 200


def test_saved_chats_belong_to_their_owner(kb):
    eli, hana = client_for(kb, "eli"), client_for(kb, "hana")
    _, events = chat_text(eli, "When do deploys happen?")
    cid = next(e["id"] for e in events if e["type"] == "conversation")
    assert [c["id"] for c in eli.get("/api/conversations").json()] == [cid]
    assert hana.get("/api/conversations").json() == []
    assert hana.get(f"/api/conversations/{cid}").status_code == 404
    hana.delete(f"/api/conversations/{cid}")
    assert eli.get(f"/api/conversations/{cid}").status_code == 200
    # continuing someone else's conversation id starts a new one instead
    _, events = chat_text(hana, "hello there", conversation_id=cid)
    assert next(e["id"] for e in events if e["type"] == "conversation") != cid


def test_admin_routes_are_admin_only_and_audited(kb):
    eli, root = client_for(kb, "eli"), client_for(kb, "root")
    for method, path in (("get", "/api/admin/users"), ("get", "/api/admin/audit"), ("get", "/api/admin/rules"),
                         ("post", "/api/rescan")):
        assert getattr(eli, method)(path).status_code == 403, path
    r = root.post("/api/admin/users", json={"name": "mo", "password": PW, "groups": ["hr"]})
    assert r.status_code == 200
    rows = root.get("/api/admin/audit").json()
    actions = [(r["user"], r["action"], r["decision"]) for r in rows["rows"]]
    assert ("root", "user.add", "ok") in actions and ("eli", "denied", "denied") in actions
    assert rows["chain"]["ok"]
    ok = root.get("/api/admin/check", params={"user": "eli", "path": str(kb["docs"] / "hr" / "salaries.md")}).json()
    assert ok["allowed"] is False and ok["label"] == "hr"


def test_rule_change_relabels_without_reembedding(kb):
    root, eli = client_for(kb, "root"), client_for(kb, "eli")
    embedded = []
    real = kb["llm"].embed_documents
    kb["llm"].embed_documents = lambda texts: embedded.extend(texts) or real(texts)
    rules = root.get("/api/admin/rules").json()["rules"]
    rules = [r for r in rules if not r["path"].endswith("/hr")] + [{"path": str(kb["docs"] / "hr"), "groups": ["hr", "eng"]}]
    assert root.put("/api/admin/rules", json={"rules": rules}).status_code == 200
    for t in threading.enumerate():  # the API re-labels in the background: wait for it
        if t.name == "rag-relabel":
            t.join(timeout=30)
    assert embedded == []  # labels changed, vectors came from the cache
    assert "salaries.md" in {d["name"] for d in eli.get("/api/documents").json()["documents"]}
    bad = root.put("/api/admin/rules", json={"rules": [{"path": "/etc", "groups": ["x"]}]})
    assert bad.status_code == 400


def test_query_log_records_the_user(kb):
    eli = client_for(kb, "eli")
    chat_text(eli, "When do deploys happen?")
    line = (kb["cfg"].data_dir / "queries.jsonl").read_text().strip().splitlines()[-1]
    assert json.loads(line)["user"] == "eli"


def test_server_token_acts_as_system_admin(kb):
    kb["cfg"].auth_token = "s3cret-token-value"
    c = TestClient(kb["app"], base_url="http://localhost")
    assert c.get("/api/documents", headers={"Authorization": "Bearer s3cret-token-value"}).status_code == 200
    assert c.get("/api/documents", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_user_who_may_read_nothing_sees_nothing(kb):
    """Regression: an empty allowed-label list must mean 'nothing', never 'no filter'."""
    kb["app"].state.ctx.policy.default_groups = ["staff"]  # public.md is now staff-only
    kb["app"].state.indexer.relabel()
    kb["auth"].add_user("guest", PW, [])
    g = client_for(kb, "guest")
    assert g.get("/api/documents").json()["documents"] == []
    assert g.get("/api/search", params={"q": "deploys thursday"}).json()["hits"] == []
    text, events = chat_text(g, "When do deploys happen?")
    sources = [s for e in events if e["type"] == "sources" for s in e["sources"]]
    assert sources == [] and "Thursday" not in text and not kb["llm"].prompts


def test_strangers_cannot_lock_a_user_out(kb):
    from fastapi.testclient import TestClient
    attacker = TestClient(kb["app"], base_url="http://localhost", client=("203.0.113.9", 4000))
    for _ in range(8):
        attacker.post("/api/login", json={"user": "eli", "password": "wrong password"})
    assert attacker.post("/api/login", json={"user": "eli", "password": PW}).status_code == 429  # the attacker is slowed
    real = TestClient(kb["app"], base_url="http://localhost", client=("198.51.100.7", 4000))
    assert real.post("/api/login", json={"user": "eli", "password": PW}).status_code == 200  # eli still gets in
