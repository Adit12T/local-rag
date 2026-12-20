"""Citation grounding: verbatim quotes, statuses, pages/lines, ALCE-style recall/precision, viewer."""
import json

from test_access import PW, client_for, kb  # noqa: F401  (kb is a fixture)
from test_pipeline import env, make_client  # noqa: F401  (env is a fixture)

from rag.citations import best_quote, ground, locate

SRC = ("Retention is configured per topic in the broker settings. The orders topic keeps messages for seven "
       "days before deletion. The team lunch is on Fridays.")


def test_best_quote_is_verbatim_and_on_point():
    quote, score = best_quote("Orders are kept for seven days [1].", SRC)
    assert quote == "The orders topic keeps messages for seven days before deletion."
    assert quote in SRC and score >= 0.5
    q2, s2 = best_quote("Invoices live in Postgres on the finance cluster.", SRC)
    assert s2 < 0.25


def test_ground_statuses_and_metrics():
    hits = [{"text": SRC, "source": "/d/kafka.md", "name": "kafka.md", "heading": "Kafka"},
            {"text": "Lunch menus change weekly.", "source": "/d/lunch.md", "name": "lunch.md", "heading": ""}]
    answer = ("The orders topic keeps messages for seven days [1]. "
              "Invoices are stored in Postgres on the finance cluster [2]. "
              "Retention is set in the broker settings for each topic [7]. "
              "This sentence has no citation at all here.")
    g = ground(answer, hits)
    by = [(x["n"], x["status"]) for x in g["items"]]
    assert by == [(1, "verified"), (2, "unsupported"), (7, "invalid")]
    assert g["uncited"] == 1
    assert g["recall"] == 1 / 3 and g["precision"] == 1 / 3
    assert g["items"][0]["quote"] in SRC and g["items"][0]["path"] == "/d/kafka.md"


def test_verifier_rejection_downgrades_a_quote():
    hits = [{"text": SRC, "source": "/k.md", "name": "k.md"}]
    answer = "The orders topic keeps messages for seven days [1]."
    v = {"segments": [{"t": answer, "s": False}]}
    assert ground(answer, hits, v)["items"][0]["status"] == "weak"


def test_pages_and_lines():
    assert locate({"heading": "page 12"}) == {"page": 12}
    assert locate({"heading": "Service.run L10-L42"}) == {"lines": [10, 42]}
    assert locate({"heading": "x", "start_line": 5, "end_line": 9}) == {"lines": [5, 9]}
    assert locate({"heading": "Intro"}) == {}


def test_pipeline_streams_and_saves_citations(env):
    env["llm"].answer = "Production deploys happen every Thursday after the change review [1]."
    c = make_client(env["cfg"], env["llm"])
    events = [json.loads(x) for x in c.post("/api/chat", json={"question": "When do production deploys happen?"}).text.splitlines()]
    cit = next(e for e in events if e["type"] == "citations")
    assert cit["items"][0]["status"] == "verified" and "Thursday" in cit["items"][0]["quote"]
    cid = next(e["id"] for e in events if e["type"] == "conversation")
    saved = c.get(f"/api/conversations/{cid}").json()[-1]
    assert saved["citations"]["recall"] == 1.0
    logged = json.loads((env["cfg"].data_dir / "queries.jsonl").read_text().splitlines()[-1])
    assert logged["citations"] == {"recall": 1.0, "precision": 1.0, "uncited": 0}  # numbers only, no quotes


def test_source_viewer_respects_access(kb):
    eli, hana = client_for(kb, "eli"), client_for(kb, "hana")
    hr = str(kb["docs"] / "hr" / "salaries.md")
    assert eli.get("/api/source", params={"path": hr}).status_code == 404
    assert eli.get("/api/source", params={"path": "/etc/passwd"}).status_code == 404
    doc = hana.get("/api/source", params={"path": hr}).json()
    assert "salary band" in doc["chunks"][0]["text"]


def test_citation_after_full_stop_stays_with_its_sentence():
    from rag.verify import segments
    a = "Deploys happen every Thursday at ten. [1] Rollbacks use the previous image every time. [2]"
    segs = [s["t"] for s in segments(a)]
    assert "".join(segs) == a and segs[0].strip().endswith("[1]") and segs[1].strip().endswith("[2]")
