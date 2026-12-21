"""The API over a real socket: things an in-process test client cannot show."""
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from test_api import Q, api_of
from test_pipeline import ScriptLLM, env, make_client  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "clients" / "python"))
from local_rag_client import LocalRag, LocalRagError, verify_webhook  # noqa: E402


@pytest.fixture()
def live(env):  # noqa: F811
    llm = ScriptLLM("llama3.2")  # small model: no agent, no checker, so one stream per answer
    app = make_client(env["cfg"], llm).app
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    t = threading.Thread(target=server.run, kwargs={"sockets": [s]}, daemon=True)
    t.start()
    while not server.started:
        time.sleep(0.02)
    key = api_of(app).keys.create("live", "x", ["query", "search", "documents:read", "documents:write"])["key"]
    yield {"rag": LocalRag(f"http://127.0.0.1:{s.getsockname()[1]}", key, retries=0), "app": app, "llm": llm}
    server.should_exit = True
    t.join(20)


def slow(state, n=200):
    def stream(messages):
        state["running"] = True
        try:
            for i in range(n):
                state["pieces"] = i
                time.sleep(0.05)
                yield f"word{i} "
        finally:
            state["running"] = False
    return stream


def until(check, seconds=5):
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(0.02)
    return False


def test_client_leaving_stops_the_model_and_frees_the_slot(live):
    state = {}
    live["llm"].chat_stream = slow(state)
    events = live["rag"].stream(Q, cache=False)
    for name, _ in events:
        if name == "delta":
            break
    assert state["running"] and api_of(live["app"]).gate.busy == 1
    events.close()  # closes the connection
    assert until(lambda: not state["running"] and api_of(live["app"]).gate.busy == 0, 3)
    assert state["pieces"] < 150 and api_of(live["app"]).limiter.active == {}


def test_text_arrives_while_it_is_written(live):
    live["llm"].chat_stream = slow({}, 20)
    times = [time.time() for name, _ in live["rag"].stream(Q, cache=False) if name == "delta"]
    assert len(times) == 20 and times[-1] - times[0] > 0.5


def test_overload_is_refused_at_once_with_retry_after(live):
    api = api_of(live["app"])
    api.gate.queue, live["llm"].chat_stream = 0, slow({}, 30)
    first = live["rag"].stream(Q, cache=False)
    next(first)
    t = time.time()
    with pytest.raises(LocalRagError) as e:
        live["rag"].query(Q, cache=False)
    assert e.value.status == 503 and e.value.retryable and time.time() - t < 1
    first.close()


def test_client_round_trip(live, tmp_path):
    rag = live["rag"]
    c = rag.create_collection("Notes")
    f = tmp_path / "pump.md"
    f.write_text("# Pump\n\nThe pump pressure limit is nine bar.\n")
    job = rag.upload(c["id"], f)
    assert job["status"] == "succeeded"
    assert "nine bar" in rag.search("pump pressure limit", collections=[c["id"]])[0]["text"]
    live["llm"].answer = "The pump pressure limit is nine bar [1]."
    live["llm"].chat_stream = ScriptLLM.chat_stream.__get__(live["llm"])
    a = rag.query("What is the pump pressure limit?", collections=[c["id"]])
    assert a["citations"][0]["status"] == "verified"
    rag.feedback(a["request_id"], True)
    assert [d["name"] for d in rag.documents(c["id"])] == ["pump.md"]


def test_webhook_check_in_the_client():
    from rag.v1.webhooks import new_secret, sign
    s, body, ts = new_secret(), b'{"type": "job.succeeded"}', int(time.time())
    h = {"Webhook-Id": "msg_1", "Webhook-Timestamp": str(ts), "Webhook-Signature": "v1,AAAA " + sign(s, "msg_1", ts, body.decode())}
    assert verify_webhook(s, h, body)["type"] == "job.succeeded"
    for bad in ({**h, "Webhook-Signature": "v1,AAAA"}, {**h, "Webhook-Timestamp": str(ts - 1000)}, {}):
        with pytest.raises(ValueError):
            verify_webhook(s, bad, body)
    with pytest.raises(ValueError):
        verify_webhook(s, h, body + b" ")
