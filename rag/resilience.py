"""Shared by the model clients: retries, a circuit breaker, per-request options and token counts.

Retries happen only before the first token (a request that already streamed text is never repeated).
When the model server is down, the breaker makes calls fail at once instead of piling up on timeouts.
"""
from __future__ import annotations

import random
import threading
import time
from contextvars import ContextVar


class Usage:
    """Tokens used by every model call made for one request (planning, answering, checking)."""

    def __init__(self):
        self.input = self.output = 0
        self.exact = False
        self.finish = "stop"

    def add(self, inp, out, finish: str | None = None):
        self.input += int(inp or 0)
        self.output += int(out or 0)
        self.exact = self.exact or bool(inp or out)
        if finish == "length":
            self.finish = "length"


USAGE: ContextVar[Usage | None] = ContextVar("rag_usage", default=None)
OPTIONS: ContextVar[dict] = ContextVar("rag_options", default={})  # {"max_tokens", "temperature"} for the answer


def record(inp, out, finish: str | None = None):
    u = USAGE.get()
    if u is not None:
        u.add(inp, out, finish)


class Breaker:
    """Opens after `threshold` failures in a row; after `cooldown` seconds one trial call is let through."""

    def __init__(self, threshold: int = 5, cooldown: float = 15.0):
        self.threshold, self.cooldown = threshold, cooldown
        self.failures, self.opened_at, self.trial = 0, 0.0, False
        self.lock = threading.Lock()

    @property
    def open(self) -> bool:
        return self.failures >= self.threshold and time.monotonic() - self.opened_at < self.cooldown

    def allow(self) -> bool:
        with self.lock:
            if self.failures < self.threshold:
                return True
            if time.monotonic() - self.opened_at < self.cooldown:
                return False
            self.opened_at = time.monotonic()  # half-open: this caller tries, the others keep failing fast
            return True

    def ok(self):
        with self.lock:
            self.failures = 0

    def failed(self):
        with self.lock:
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = time.monotonic()


RETRY_STATUS = (502, 503, 504)


def send(breaker: Breaker, post, unavailable: type[Exception], where: str, retries: int = 2):
    """Run `post()` (-> requests.Response) with retries and the breaker. Raises `unavailable` when it is down."""
    import requests
    if not breaker.allow():
        raise unavailable(f"Cannot reach {where} (it failed repeatedly; trying again shortly)")
    for attempt in range(retries + 1):
        try:
            r = post()
        except requests.ConnectionError as e:
            error: Exception | None = e
        except requests.Timeout as e:  # it accepted the request but never answered: do not repeat the work
            breaker.failed()
            raise unavailable(f"{where} did not answer in time") from e
        else:
            if r.status_code not in RETRY_STATUS:
                breaker.ok()
                return r
            error = None
            r.close()
        if attempt < retries:
            time.sleep(random.uniform(0, min(2.0, 0.25 * 2 ** attempt)))
    breaker.failed()
    raise unavailable(f"Cannot reach {where}" + (". Is it running? (`ollama serve`)" if "Ollama" in where else "")) from error
