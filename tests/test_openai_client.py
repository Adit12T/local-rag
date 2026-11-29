"""OpenAI-compatible provider, against a local server that speaks the Chat Completions and Embeddings format.

    python -m pytest tests/test_openai_client.py -q
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import load_config  # noqa: E402
from rag.ollama_client import OllamaError  # noqa: E402
from rag.openai_client import OpenAICompatible, to_openai  # noqa: E402

SEEN: list[dict] = []


class FakeOpenAI(BaseHTTPRequestHandler):
    json_schema_supported = True

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append({"path": self.path, "auth": self.headers.get("Authorization"), **req})
        if self.path == "/v1/embeddings":
            # returned out of order on purpose: the client must sort by index
            data = [{"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(req["input"])]
            return self._send({"data": list(reversed(data))})
        fmt = (req.get("response_format") or {}).get("type")
        if fmt == "json_schema" and not FakeOpenAI.json_schema_supported:
            return self._send({"error": {"message": "json_schema not supported"}}, 400)
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in ("Port ", "8431."):
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            return None
        if req.get("tools"):
            return self._send({"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "search", "arguments": "{\"query\": \"billing port\"}"}}]}}]})
        if fmt in ("json_schema", "json_object"):
            return self._send({"choices": [{"message": {"content": "{\"answer\": \"yes\"}"}}]})
        return self._send({"choices": [{"message": {"content": "ok"}}]})

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def client():
    server = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield OpenAICompatible(f"http://127.0.0.1:{server.server_port}/v1/", "sk-test", "text-embedding-3-small", "gpt-5-mini")
    server.shutdown()


def test_embeddings_keep_input_order_and_send_the_key(client):
    SEEN.clear()
    assert client.embed_documents(["a", "bbb", "cc"]) == [[1.0, 1.0], [3.0, 1.0], [2.0, 1.0]]
    assert SEEN[0]["auth"] == "Bearer sk-test" and SEEN[0]["model"] == "text-embedding-3-small"
    assert client.signature.startswith("openai|http://127.0.0.1")


def test_streaming_answer(client):
    assert "".join(client.chat_stream([{"role": "user", "content": "port?"}])) == "Port 8431."


def test_structured_output_falls_back_to_json_mode(client):
    assert client.chat_json([{"role": "user", "content": "q"}], {"type": "object"}) == {"answer": "yes"}
    FakeOpenAI.json_schema_supported = False
    try:
        SEEN.clear()
        assert client.chat_json([{"role": "user", "content": "q"}], {"type": "object"}) == {"answer": "yes"}
        assert [s.get("response_format", {}).get("type") for s in SEEN] == ["json_schema", "json_object"]
    finally:
        FakeOpenAI.json_schema_supported = True


def test_tool_calls_come_back_in_ollama_shape(client):
    msg = client.chat_tools([{"role": "user", "content": "q"}], [{"type": "function", "function": {"name": "search"}}])
    assert msg["tool_calls"] == [{"id": "call_1", "function": {"name": "search", "arguments": {"query": "billing port"}}}]


def test_history_translation_gives_every_tool_call_a_result():
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "function": {"name": "search", "arguments": {"query": "x"}}},
            {"function": {"name": "read", "arguments": {"path": "y"}}}]},   # no id: Ollama-style
        {"role": "tool", "tool_name": "search", "content": "result"},       # only one of two was run
        {"role": "system", "content": "1 step left"},
    ]
    out = to_openai(history)
    calls = out[1]["tool_calls"]
    assert calls[0]["id"] == "a" and json.loads(calls[0]["function"]["arguments"]) == {"query": "x"}
    assert [m["tool_call_id"] for m in out if m["role"] == "tool"] == ["a", calls[1]["id"]]
    assert out[3]["content"] == "skipped" and out[-1]["role"] == "system"


def test_grounding_models_are_local_only(client, tmp_path):
    with pytest.raises(OllamaError):
        client.guardian_check("m", "doc", "claim")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"paths: [{tmp_path}]\nprovider: openai\nverify: guardian\n")
    with pytest.raises(SystemExit, match="needs a local Ollama model"):
        load_config(str(cfg))
