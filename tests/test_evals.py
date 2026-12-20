"""Eval store, runner, comparison, synthetic generation, feedback and online metrics."""
import json
import time

import pytest

from test_pipeline import env, make_client  # noqa: F401  (env is a fixture)

from rag.evals import (EvalStore, aggregate, bootstrap_ci, citation_validity, clean_overrides, compare,
                       generate_cases, retrieval_metrics)

GOLDEN = """
- question: How long does the orders topic keep messages?
  expect: kafka.md
  answer_contains: [seven days]
- question: When do production deploys happen?
  expect: deploy.md
- question: Where are invoices stored?
  expect: [billing.md]
- question: Who won the 2030 football world cup final?
  unanswerable: true
"""


def wait_run(client, run, timeout=30):
    t = time.time()
    while time.time() - t < timeout:
        r = client.get(f"/api/eval/runs/{run}").json()
        if r["run"]["status"] != "running":
            return r
        time.sleep(0.1)
    raise AssertionError("run did not finish")


def test_retrieval_metric_math():
    m = retrieval_metrics(["/a/x.md", "/a/kafka.md", "/a/y.md"], {"expect": "kafka.md"})
    assert m["rank"] == 2 and m["hit@1"] == 0 and m["hit@5"] == 1 and m["mrr"] == 0.5
    assert m["ndcg@10"] == pytest.approx(1 / 1.5849625, rel=1e-4)
    multi = retrieval_metrics(["/kafka.md", "/x.md", "/billing.md"], {"expect": ["kafka.md", "billing.md"]})
    assert multi["rank"] == 3 and multi["recall@10"] == 1 and multi["mrr"] == 1
    half = retrieval_metrics(["/kafka.md"], {"expect": ["kafka.md", "nope.md"]})
    assert half["rank"] is None and half["recall@10"] == 0.5 and half["hit@5"] == 0
    assert retrieval_metrics(["/x"], {"unanswerable": True}) == {}


def test_bootstrap_and_citations():
    lo, hi = bootstrap_ci([0, 1] * 20)
    assert 0.3 < lo < 0.5 < hi < 0.7
    assert bootstrap_ci([1, 1]) is None
    assert citation_validity("A [1]. B [2, 3]. C [9].", 3) == 0.75
    assert citation_validity("no citations", 3) is None
    agg = aggregate([{"unanswerable": True, "abstained": True, "latency_ms": 10},
                     {"unanswerable": False, "abstained": True, "latency_ms": 30},
                     {"unanswerable": False, "abstained": False, "hit@5": 1.0, "latency_ms": 20}])
    assert agg["abstain_recall"] == 1 and agg["abstain_precision"] == 0.5 and agg["false_abstain"] == 0.5
    assert agg["latency_p50"] == 20


def test_overrides_are_limited_to_tunable_settings():
    fields = {"top_k", "retrieval_mode", "paths", "auth_token"}
    assert clean_overrides({"top_k": "8", "retrieval_mode": "dense"}, fields) == {"top_k": 8, "retrieval_mode": "dense"}
    for bad in ({"paths": ["/"]}, {"auth_token": "x"}, {"data_dir": "/tmp"}):
        with pytest.raises(ValueError):
            clean_overrides(bad, fields | {"data_dir"})


def test_dashboard_runs_and_compares(env):
    c = make_client(env["cfg"], env["llm"])
    ds = c.post("/api/eval/datasets", json={"name": "golden"}).json()["id"]
    assert c.post(f"/api/eval/datasets/{ds}/import", json={"yaml": GOLDEN}).json()["added"] == 4
    assert c.post(f"/api/eval/datasets/{ds}/import", json={"yaml": "{not: a list}"}).status_code == 400
    assert "orders topic" in c.get(f"/api/eval/datasets/{ds}/export").text

    retrieval = c.post("/api/eval/runs", json={"dataset": ds, "kind": "retrieval"}).json()["run"]
    r = wait_run(c, retrieval)
    m = r["run"]["metrics"]
    assert r["run"]["status"] == "done" and r["run"]["done"] == 4
    assert m["hit@5"] == 1.0 and m["mrr"] > 0.6 and m["abstain_recall"] == 1.0

    full = c.post("/api/eval/runs", json={"dataset": ds, "kind": "answers", "name": "full"}).json()["run"]
    plain = c.post("/api/eval/runs", json={"dataset": ds, "kind": "answers", "preset": "plain"}).json()["run"]
    rf, rp = wait_run(c, full), wait_run(c, plain)
    assert rf["run"]["status"] == rp["run"]["status"] == "done"
    assert rp["run"]["overrides"]["corrective"] is False and rf["run"]["config_hash"] != rp["run"]["config_hash"]
    assert all("llm_calls" in x for x in rf["results"])
    cmp = c.get(f"/api/eval/compare?a={plain}&b={full}").json()
    assert cmp["cases"] == 4 and "llm_calls" in cmp["metrics"] and "fixed" in cmp and "broken" in cmp

    bad = c.post("/api/eval/runs", json={"dataset": ds, "kind": "retrieval", "overrides": {"paths": ["/etc"]}})
    assert bad.status_code == 400


def test_runs_do_not_change_live_settings(env):
    c = make_client(env["cfg"], env["llm"])
    ds = c.post("/api/eval/datasets", json={"name": "g"}).json()["id"]
    c.post(f"/api/eval/datasets/{ds}/import", json={"yaml": GOLDEN})
    run = c.post("/api/eval/runs", json={"dataset": ds, "kind": "retrieval",
                                         "overrides": {"retrieval_mode": "keyword", "top_k": 2}}).json()["run"]
    wait_run(c, run)
    assert env["cfg"].retrieval_mode == "hybrid" and env["cfg"].top_k == 4


def test_compare_flags_broken_cases(tmp_path):
    s = EvalStore(tmp_path / "e.sqlite")
    ds = s.dataset_id("x")
    s.add_cases(ds, [{"question": f"q{i}"} for i in range(4)])
    ids = [c["id"] for c in s.cases(ds)]
    a = s.new_run(ds, "a", "retrieval", {}, {}, 4, "t")
    b = s.new_run(ds, "b", "retrieval", {"top_k": 2}, {}, 4, "t")
    for i, cid in enumerate(ids):
        s.put_result(a, cid, {"question": f"q{i}", "hit@5": 1.0, "mrr": 1.0})
        s.put_result(b, cid, {"question": f"q{i}", "hit@5": 0.0 if i == 0 else 1.0, "mrr": 0.5})
    c = compare(s, a, b)
    assert [x["question"] for x in c["broken"]] == ["q0"] and not c["fixed"]
    assert c["metrics"]["mrr"]["delta"] == -0.5 and c["metrics"]["mrr"]["ci"] == (-0.5, -0.5)


def test_synthetic_cases_need_a_verbatim_quote(env):
    llm, ix = env["llm"], env["ix"]
    answers = iter([
        {"question": "How long are orders kept?", "answer": "seven days",
         "quote": "The orders topic keeps messages for seven days before deletion.",
         "unanswerable_question": "How long are refunds kept?"},
        {"answer": "unknown"},  # closed-book check: the model cannot answer without the document
        {"question": "Invented?", "answer": "x", "quote": "this sentence is not in the passage at all"},
    ])
    original = llm.chat_json
    llm.chat_json = lambda messages, schema: next(answers, {}) if "question" in schema.get("properties", {}) or \
        set(schema.get("properties", {})) == {"answer"} else original(messages, schema)
    items = generate_cases(ix, llm, n=2, files=[str(env["docs"] / "kafka.md")])
    qs = {i["question"]: i for i in items}
    assert "How long are orders kept?" in qs and qs["How long are orders kept?"]["expect"] == "kafka.md"
    assert qs["How long are refunds kept?"]["unanswerable"] is True
    assert "Invented?" not in qs


def test_generated_cases_wait_for_review(env):
    c = make_client(env["cfg"], env["llm"])
    ds = c.post("/api/eval/datasets", json={"name": "gen"}).json()["id"]
    store = c.app.state.ctx.extras["eval_store"]
    store.add_cases(ds, [{"question": "Generated?", "expect": "kafka.md"}], status="review")
    assert c.get(f"/api/eval/datasets/{ds}/cases").json()["cases"] == []
    review = c.get(f"/api/eval/datasets/{ds}/cases?status=review").json()["cases"]
    c.patch(f"/api/eval/cases/{review[0]['id']}", json={"status": "active"})
    assert len(c.get(f"/api/eval/datasets/{ds}/cases").json()["cases"]) == 1
    job = c.post(f"/api/eval/datasets/{ds}/generate", json={"n": 1}).json()["job"]
    for _ in range(100):
        if c.get(f"/api/eval/jobs/{job}").json()["status"] != "running":
            break
        time.sleep(0.05)
    assert c.get(f"/api/eval/jobs/{job}").json()["status"] == "done"


def test_feedback_joins_online_metrics(env):
    c = make_client(env["cfg"], env["llm"])
    events = [json.loads(x) for x in c.post("/api/chat", json={"question": "When do production deploys happen?"}).text.splitlines()]
    trace = next(e["trace_id"] for e in events if e["type"] == "done")
    assert c.post("/api/feedback", json={"trace_id": trace, "thumb": -1, "comment": "too vague"}).json()["ok"]
    c.post("/api/chat", json={"question": "Who won the 2030 football world cup final?"})
    o = c.get("/api/eval/online").json()
    assert o["queries"] == 2 and o["thumbs_down"] == 1 and o["recent_down"][0]["comment"] == "too vague"
    assert o["series"][-1]["queries"] == 2 and 0 < o["abstain_rate"] <= 1
    saved = c.get(f"/api/conversations/{next(e['id'] for e in events if e['type'] == 'conversation')}").json()
    assert saved[-1]["trace_id"] == trace


def test_search_lab_marks_become_cases(env):
    c = make_client(env["cfg"], env["llm"])
    r = c.post("/api/eval/cases/from-search", json={"question": "orders retention", "expect": ["kafka.md"]}).json()
    cases = c.get(f"/api/eval/datasets/{r['dataset']}/cases").json()["cases"]
    assert cases[0]["expect"] == "kafka.md" and cases[0]["tags"] == ["search-lab"]
