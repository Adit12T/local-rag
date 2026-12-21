"""Small client for the local-rag API. One file; copy it into your project (needs `requests`).

    from local_rag_client import LocalRag
    rag = LocalRag("http://127.0.0.1:8000", key="lrag_...")      # or set LOCAL_RAG_KEY
    print(rag.query("When do deploys happen?")["answer"])
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import random
import time
import uuid
from pathlib import Path
from typing import Iterator

import requests


class LocalRagError(Exception):
    """An error answer from the server; `code` and `retryable` come from its problem details."""

    def __init__(self, status: int, problem: dict):
        super().__init__(f"{problem.get('title', 'error')}: {problem.get('detail', '')} "
                         f"(HTTP {status}, {problem.get('request_id', '')})")
        self.status, self.problem = status, problem
        self.code, self.retryable = problem.get("code", ""), bool(problem.get("retryable"))


class LocalRag:
    def __init__(self, url: str = "http://127.0.0.1:8000", key: str | None = None, timeout: float = 330, retries: int = 3):
        self.base, self.timeout, self.retries = url.rstrip("/") + "/v1", timeout, retries
        self.http = requests.Session()
        self.http.headers["Authorization"] = f"Bearer {key or os.environ['LOCAL_RAG_KEY']}"

    def call(self, method: str, path: str, stream: bool = False, **kw) -> requests.Response:
        """One request. Waits and retries on 429 and 503 (nothing was done yet), as Retry-After asks."""
        for attempt in range(self.retries + 1):
            r = self.http.request(method, self.base + path, timeout=(5, self.timeout), stream=stream, **kw)
            if r.ok:
                return r
            try:
                problem = r.json()
            except ValueError:
                problem = {"title": r.reason, "detail": r.text[:200]}
            error = LocalRagError(r.status_code, problem)
            wait = float(r.headers.get("Retry-After") or 2 ** attempt)
            if r.status_code not in (429, 503) or attempt == self.retries or wait > 60:
                raise error
            time.sleep(wait + random.random())
        raise AssertionError("unreachable")

    # ---------- questions ----------

    def query(self, question: str, **options) -> dict:
        """options: history, collections, documents, mode, max_tokens, include_contexts, allow_degraded, ..."""
        return self.call("POST", "/query", json={"question": question, **options}).json()

    def stream(self, question: str, **options) -> Iterator[tuple[str, dict]]:
        """Yields (event, data): meta, sources, delta, replace, citations, done.
        On `replace`, show its text instead of everything received so far."""
        with self.call("POST", "/query", stream=True, json={"question": question, "stream": True, **options}) as r:
            event, data = "", []
            for line in r.iter_lines(decode_unicode=True):
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data.append(line[6:])
                elif not line and data:
                    body = json.loads("\n".join(data))
                    if event == "error":
                        raise LocalRagError(body.get("status", 500), body)
                    yield event, body
                    event, data = "", []

    def search(self, query: str, **options) -> list[dict]:
        return self.call("POST", "/search", json={"query": query, **options}).json()["results"]

    def feedback(self, request_id: str, good: bool, comment: str = ""):
        self.call("POST", "/feedback", json={"request_id": request_id, "rating": "up" if good else "down", "comment": comment})

    # ---------- documents ----------

    def pages(self, path: str) -> Iterator[dict]:
        cursor = None
        while True:
            page = self.call("GET", path, params={"cursor": cursor} if cursor else None).json()
            yield from page["data"]
            cursor = page["next_cursor"]
            if not cursor:
                return

    def collections(self) -> list[dict]:
        return list(self.pages("/collections"))

    def documents(self, collection: str) -> list[dict]:
        return list(self.pages(f"/collections/{collection}/documents"))

    def create_collection(self, name: str, groups: list[str] | None = None) -> dict:
        return self.call("POST", "/collections", json={"name": name, "groups": groups}, headers=self._once()).json()

    def upload(self, collection: str, *paths: str | Path, wait: bool = True) -> dict:
        files = [("files", (Path(p).name, Path(p).read_bytes())) for p in paths]
        job = self.call("POST", f"/collections/{collection}/documents", files=files, headers=self._once()).json()
        return self.wait(job["id"]) if wait else job

    def add_texts(self, collection: str, texts: dict[str, str], wait: bool = True) -> dict:
        """texts: {"name.md": "content"}"""
        job = self.call("POST", f"/collections/{collection}/texts", headers=self._once(),
                        json={"documents": [{"name": n, "text": t} for n, t in texts.items()]}).json()
        return self.wait(job["id"]) if wait else job

    def wait(self, job_id: str, timeout: float = 600) -> dict:
        end = time.time() + timeout
        while True:
            r = self.call("GET", f"/jobs/{job_id}")
            job = r.json()
            if job["status"] in ("succeeded", "failed", "cancelled"):
                return job
            if time.time() > end:
                raise TimeoutError(f"job {job_id} is still {job['status']}")
            time.sleep(min(float(r.headers.get("Retry-After", 1)), 2))

    @staticmethod
    def _once() -> dict:
        """Lets the server recognise a repeated request, so a retry never does the work twice."""
        return {"Idempotency-Key": uuid.uuid4().hex}


def verify_webhook(secret: str, headers, body: bytes, tolerance_s: int = 300) -> dict:
    """Check the signature of a webhook call and return its event. Raises ValueError when it is not genuine."""
    h = {k.lower(): v for k, v in dict(headers).items()}
    try:
        msg, ts, given = h["webhook-id"], h["webhook-timestamp"], h["webhook-signature"]
        age = abs(time.time() - int(ts))
    except (KeyError, ValueError):
        raise ValueError("missing or malformed webhook headers") from None
    if age > tolerance_s:
        raise ValueError("the webhook is too old")
    mac = hmac.new(base64.b64decode(secret.removeprefix("whsec_")), f"{msg}.{ts}.".encode() + body, hashlib.sha256)
    want = "v1," + base64.b64encode(mac.digest()).decode()
    if not any(hmac.compare_digest(want.encode(), g.encode()) for g in given.split()):
        raise ValueError("wrong webhook signature")
    return json.loads(body)
