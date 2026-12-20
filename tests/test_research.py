"""Research assistant: plan approval, budgets, verified evidence cards, section checks, resume, access."""
import json
import re
import time

import pytest
from fastapi.testclient import TestClient

from test_access import CANARY, PW, client_for, kb  # noqa: F401  (kb is a fixture)
from test_pipeline import ScriptLLM, env, make_client  # noqa: F401  (env is a fixture)

from rag.research import Budget, Researcher


class ResearchLLM(ScriptLLM):
    def __init__(self, plan=None):
        super().__init__()
        self.plan = plan

    def chat_json(self, messages, schema):
        props = set(schema.get("properties", {}))
        if props == {"title", "sections"}:
            if self.plan is None:
                raise RuntimeError("no plan")
            return self.plan
        if props == {"cards"}:
            passage = messages[-1]["content"].split("<<<\n", 1)[1].split("\n>>>", 1)[0]
            first = re.split(r"(?<=[.!?])\s+", passage.strip().split("\n")[-1])[0]
            return {"cards": [{"claim": first, "quote": first},
                              {"claim": "Invented", "quote": "this quote is not in the passage at all"}]}
        return super().chat_json(messages, schema)


def section_writer(messages):
    user = messages[-1]["content"]
    if "Evidence cards:" in user:
        cards = re.findall(r"^\[(C\d+)\] (.+?) \(quote:", user, re.M)
        lines = [f"{claim.rstrip('.')} [{cid}]." for cid, claim in cards[:2]]
        if cards:
            lines.append(f"The moon is made of green cheese [{cards[0][0]}].")
        return " ".join(lines)
    return "Deploys are weekly and topics keep messages for days [1]."


PLAN = {"title": "Release practices", "sections": [
    {"title": "Deploy schedule", "goal": "when deploys happen", "queries": ["production deploys Thursday", "rollbacks container image"]},
    {"title": "Kafka retention", "goal": "how long topics keep data", "queries": ["orders topic retention days"]}]}


def wait_status(c, jid, want, timeout=20):
    t = time.time()
    while time.time() - t < timeout:
        j = c.get(f"/api/research/{jid}").json()["job"]
        if j["status"] in want:
            return j
        time.sleep(0.05)
    raise AssertionError(f"job stuck at {j['status']}")


def test_verify_section_flags_and_cleans():
    cards = {"C1": {"quote": "Deploys happen every Thursday.", "claim": "Deploys are on Thursday"}}
    text, check = Researcher.verify_section("Deploys happen every Thursday [C1].\nThe moon is cheese [C1, C9].", cards)
    assert check == {"checked": 2, "unsupported": 1, "bad_ids": 1}
    assert text.startswith("Deploys happen every Thursday [C1].") and "⚠️" in text.split("\n")[1]
    # citation after the full stop stays with its sentence
    text, check = Researcher.verify_section("Deploys happen every Thursday. [C1] Next one.", cards)
    assert check == {"checked": 1, "unsupported": 0, "bad_ids": 0} and "Thursday. [C1]" in text


def test_budget_counts_live_model_calls():
    class C:
        calls = 0
    c = C()
    b = Budget({"llm_calls": 3}, None, c)
    c.calls = 2
    assert b.left("llm_calls") == 1
    b.sync()
    assert b.used["llm_calls"] == 2 and c.calls == 0 and b.left("llm_calls") == 1
    c.calls = 1
    assert b.out() == "llm_calls"


def test_plan_approve_research_report(env):
    llm = ResearchLLM(PLAN)
    llm.answer = section_writer
    c = make_client(env["cfg"], llm)
    jid = c.post("/api/research", json={"question": "How do we release software?"}).json()["id"]
    j = wait_status(c, jid, {"awaiting_approval"})
    assert j["plan"]["title"] == "Release practices" and j["cards"] == 0  # nothing searched before approval
    edited = {**PLAN, "sections": PLAN["sections"] + [{"title": "Added by me", "queries": ["invoices postgres"]}]}
    assert c.post(f"/api/research/{jid}/approve", json={"plan": edited}).json()["ok"]
    j = wait_status(c, jid, {"done", "failed"})
    assert j["status"] == "done", j["error"]
    report = j["report"]
    assert report.startswith("# Release practices") and "## Added by me" in report and "## Sources" in report
    assert re.search(r"Thursday[^\n]*\[\d\]", report)  # card ids became source numbers
    assert "⚠️" in report and "flagged as not supported" in report  # the invented moon sentence
    assert "[C" not in report
    events = c.get(f"/api/research/{jid}").json()["events"]
    cards = [card for e in events if e["type"] == "cards" for card in e["cards"]]
    assert cards and all(card["quote"] != "this quote is not in the passage at all" for card in cards)
    assert {"deploy.md", "kafka.md", "billing.md"} <= {card["name"] for card in cards}
    md = c.get(f"/api/research/{jid}/export?format=md")
    assert md.text == report
    docx = c.get(f"/api/research/{jid}/export?format=docx")
    assert docx.status_code == 200 and docx.content[:2] == b"PK"


def test_small_model_and_failed_planner_still_work(env):
    llm = ResearchLLM(None)  # planner fails -> heuristic outline
    llm.answer = section_writer
    c = make_client(env["cfg"], llm)
    jid = c.post("/api/research", json={"question": "kafka retention", "auto_approve": True}).json()["id"]
    j = wait_status(c, jid, {"done", "failed"})
    assert j["status"] == "done" and [s["title"] for s in j["plan"]["sections"]][0] == "Background"


def test_budget_stops_early_and_says_so(env):
    llm = ResearchLLM(PLAN)
    llm.answer = section_writer
    c = make_client(env["cfg"], llm)
    jid = c.post("/api/research", json={"question": "releases", "auto_approve": True, "budget": {"searches": 1}}).json()["id"]
    j = wait_status(c, jid, {"done", "failed"})
    assert j["used"]["searches"] == 1
    events = c.get(f"/api/research/{jid}").json()["events"]
    assert any(e.get("stage") == "budget" for e in events)
    assert next(e for e in events if e["type"] == "done")["stopped_by"] == "searches"


def test_resume_after_restart_skips_finished_sections(env):
    llm = ResearchLLM(PLAN)
    llm.answer = section_writer
    c = make_client(env["cfg"], llm)
    r = c.app.state.ctx.extras["research"]
    jid = c.post("/api/research", json={"question": "releases"}).json()["id"]
    wait_status(c, jid, {"awaiting_approval"})
    # simulate: first section done, then the server stopped
    r.store.update(jid, status="interrupted", sections={"Deploy schedule": {"text": "Done before [C1].", "check":
                   {"checked": 1, "unsupported": 0, "bad_ids": 0}, "cards": ["C1"]}},
                   cards=[{"id": "C1", "section": "Deploy schedule", "claim": "x", "quote": "y", "path": "/d/deploy.md",
                           "name": "deploy.md", "heading": "", "web": False, "chunk": "seen"}])
    assert c.post(f"/api/research/{jid}/resume").json()["ok"]
    j = wait_status(c, jid, {"done", "failed"})
    searches = [e for e in c.get(f"/api/research/{jid}").json()["events"] if e["type"] == "search"]
    assert all(e["section"] == 1 for e in searches)  # only the unfinished section was researched
    assert "Done before" in j["report"]


def test_jobs_belong_to_their_owner_and_use_their_access(kb):
    llm = kb["llm"]
    eli, hana = client_for(kb, "eli"), client_for(kb, "hana")
    r = kb["app"].state.ctx.extras["research"]
    r.llm = ResearchLLM({"title": "Pay", "sections": [{"title": "Salary bands", "queries": ["salary band level five code word"]}]})
    r.llm.answer = section_writer
    jid = eli.post("/api/research", json={"question": "salary bands", "auto_approve": True}).json()["id"]
    j = wait_status(eli, jid, {"done", "failed"})
    assert CANARY not in json.dumps(eli.get(f"/api/research/{jid}").json())
    assert hana.get(f"/api/research/{jid}").status_code == 404
    assert hana.get("/api/research").json()["jobs"] == []
    assert hana.delete(f"/api/research/{jid}").status_code == 404
    assert j["status"] == "done"


def test_web_needs_web_search_enabled(env):
    c = make_client(env["cfg"], ResearchLLM(PLAN))
    assert c.post("/api/research", json={"question": "anything", "web": True}).status_code == 400


def test_quote_fallback_uses_query_when_model_cards_are_invalid(env):
    class BadCards(ResearchLLM):
        def chat_json(self, messages, schema):
            if set(schema.get("properties", {})) == {"cards"}:
                return {"cards": [{"claim": "made up", "quote": "not in the passage"}]}
            return super().chat_json(messages, schema)
    llm = BadCards({"title": "T", "sections": [{"title": "Background", "queries": ["production deploys Thursday"]}]})
    llm.answer = section_writer
    c = make_client(env["cfg"], llm)
    jid = c.post("/api/research", json={"question": "When do deploys happen?", "auto_approve": True}).json()["id"]
    j = wait_status(c, jid, {"done", "failed"})
    assert j["cards"] >= 1 and "Thursday" in j["report"]


def test_uncited_section_falls_back_to_the_evidence(env):
    llm = ResearchLLM({"title": "T", "sections": [{"title": "Deploys", "queries": ["production deploys Thursday"]}]})
    llm.answer = lambda messages: "I could not find that in the indexed files."
    c = make_client(env["cfg"], llm)
    jid = c.post("/api/research", json={"question": "When do deploys happen?", "auto_approve": True}).json()["id"]
    j = wait_status(c, jid, {"done", "failed"})
    body = j["report"].split("## Deploys", 1)[1]
    assert "Thursday" in body and re.search(r"\[\d\]", body) and "could not find" not in body
