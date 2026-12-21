"""Client for any OpenAI-compatible API (OpenAI, Azure OpenAI v1, LiteLLM, vLLM, ...).

Same interface as `Ollama`, so the pipeline does not know which one it talks to. Messages keep the
Ollama shape inside the app; tool calls are translated here at the boundary.

Hosted mode sends document chunks and questions to the provider. Use it only for files you are
allowed to send there.
"""
import json
import logging
from typing import Iterator

import requests

from .ollama_client import ModelUnavailable, OllamaError
from .resilience import OPTIONS, Breaker, record, send

log = logging.getLogger("rag.openai")


class OpenAICompatible:
    def __init__(self, base_url: str, api_key: str, embed_model: str, chat_model: str,
                 temperature: float = 0.1, timeout: int = 120):
        self.url = base_url.rstrip("/")
        self.api_key = api_key
        self.embed_model = embed_model
        self.chat_model = chat_model
        self.temperature = temperature
        self.timeout = timeout
        self.breaker = Breaker()

    def ping(self) -> bool:
        """Hosted APIs bill or limit probes, so readiness only looks at recent failures."""
        return not self.breaker.open

    @property
    def signature(self) -> str:
        """Vectors from another provider or model are not comparable; a change triggers a re-index."""
        return f"openai|{self.url}|{self.embed_model}"

    def _post(self, route: str, payload: dict, stream: bool = False) -> requests.Response:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = send(self.breaker, lambda: requests.post(self.url + route, json=payload, headers=headers, stream=stream,
                                                     timeout=self.timeout),
                 ModelUnavailable, f"the model API at {self.url}")
        if r.status_code in (401, 403):
            raise OllamaError(f"The model API refused the key (HTTP {r.status_code}); check openai_api_key")
        if not r.ok:
            raise OllamaError(f"Model API error {r.status_code}: {r.text[:300]}")
        return r

    # --- Embeddings ------------------------------------------------------------------------------
    def _embed(self, texts: list[str], batch: int = 64) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            data = self._post("/embeddings", {"model": self.embed_model, "input": texts[i:i + batch]}).json()["data"]
            out.extend(d["embedding"] for d in sorted(data, key=lambda d: d["index"]))
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    # --- Chat ------------------------------------------------------------------------------------
    def _chat(self, messages: list[dict], **extra) -> dict:
        payload = {"model": self.chat_model, "messages": to_openai(messages), "temperature": 0, **extra}
        data = self._post("/chat/completions", payload).json()
        used = data.get("usage") or {}
        record(used.get("prompt_tokens"), used.get("completion_tokens"))
        return data["choices"][0]["message"]

    def chat_stream(self, messages: list[dict]) -> Iterator[str]:
        payload = {"model": self.chat_model, "messages": to_openai(messages), "stream": True,
                   "temperature": self.temperature}
        payload.update({k: v for k, v in OPTIONS.get().items() if v is not None})
        with self._post("/chat/completions", payload, stream=True) as r:
            for line in r.iter_lines():
                if not line or not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                choices = json.loads(data).get("choices") or [{}]
                piece = (choices[0].get("delta") or {}).get("content")
                if piece:
                    yield piece
                if choices[0].get("finish_reason") == "length":
                    record(0, 0, "length")

    def chat_json(self, messages: list[dict], schema: dict) -> dict:
        """Structured output: JSON schema where supported, plain JSON mode otherwise."""
        try:
            msg = self._chat(messages, response_format={
                "type": "json_schema", "json_schema": {"name": "result", "schema": schema}})
        except OllamaError as e:
            if "400" not in str(e):
                raise
            log.info("json_schema not supported by this endpoint; using JSON mode")
            msg = self._chat(messages + [{"role": "system", "content": "Reply with one JSON object matching: "
                                          + json.dumps(schema)}], response_format={"type": "json_object"})
        out = json.loads(msg.get("content") or "")
        if not isinstance(out, dict):
            raise OllamaError("structured output was not a JSON object")
        return out

    def chat_tools(self, messages: list[dict], tools: list[dict]) -> dict:
        """Returns the reply in Ollama's shape: {"content": str, "tool_calls": [{"id", "function": {...}}]}."""
        msg = self._chat(messages, tools=tools)
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {}
            calls.append({"id": c.get("id"), "function": {"name": fn.get("name", ""), "arguments": args}})
        return {"content": msg.get("content") or "", "tool_calls": calls}

    def guardian_check(self, *_a, **_k) -> bool:
        raise OllamaError("verify: guardian needs a local Ollama model; use verify: llm with a hosted provider")

    check = guardian_check


def to_openai(messages: list[dict]) -> list[dict]:
    """Ollama-shaped history -> OpenAI: tool calls get ids and string arguments; tool results point at them."""
    out, pending = [], []

    def flush():  # every tool call needs a result, including ones the agent chose not to run
        while pending:
            out.append({"role": "tool", "tool_call_id": pending.pop(0), "content": "skipped"})

    for m in messages:
        if m.get("role") != "tool":
            flush()
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls = []
            for i, c in enumerate(m["tool_calls"]):
                fn = c.get("function", {})
                call_id = c.get("id") or f"call_{len(out)}_{i}"
                pending.append(call_id)
                calls.append({"id": call_id, "type": "function",
                              "function": {"name": fn.get("name", ""),
                                           "arguments": json.dumps(fn.get("arguments", {}))}})
            out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": calls})
        elif m.get("role") == "tool":
            out.append({"role": "tool", "tool_call_id": pending.pop(0) if pending else "call_unknown",
                        "content": m.get("content", "")})
        else:
            out.append({"role": m["role"], "content": m.get("content", "")})
    flush()
    return out
