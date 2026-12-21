"""Per-key limits and the queue in front of the language model.

One local model answers one (or a few) questions at a time. Without a queue limit, a burst of requests
would all wait and all time out; here the extra ones get 503 + Retry-After at once.
In memory, for one process (the embedded vector store allows only one anyway).
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager

from .db import Db
from .problems import ApiError


class Bucket:
    def __init__(self, per_minute: int):
        self.cap, self.rate = float(per_minute), per_minute / 60.0
        self.level, self.at = self.cap, time.monotonic()

    def take(self) -> tuple[bool, int, float]:
        """(allowed, remaining, seconds until the next request is allowed)"""
        now = time.monotonic()
        self.level = min(self.cap, self.level + (now - self.at) * self.rate)
        self.at = now
        if self.level >= 1:
            self.level -= 1
            return True, int(self.level), 0.0
        return False, 0, (1 - self.level) / self.rate


class Limiter:
    def __init__(self, cfg, db: Db):
        self.cfg, self.db = cfg, db
        self.buckets: dict[str, Bucket] = {}
        self.active: dict[str, int] = {}
        self.lock = threading.Lock()

    def request(self, key) -> tuple[bool, dict, float]:
        """Count one request. Returns (allowed, headers, retry_after)."""
        per_minute = max(1, key.limits.get("requests_per_minute") or self.cfg.api_requests_per_minute)
        with self.lock:
            b = self.buckets.get(key.id)
            if b is None or b.cap != per_minute:
                b = self.buckets[key.id] = Bucket(per_minute)
            ok, left, wait = b.take()
        reset = max(1, round((b.cap - b.level) / b.rate))
        # draft-ietf-httpapi-ratelimit-headers: still a draft, so treat these two as experimental
        return ok, {"RateLimit-Policy": f'"requests";q={per_minute};w=60',
                    "RateLimit": f'"requests";r={left};t={reset}'}, wait

    def quota(self, key):
        limit = key.limits.get("tokens_per_day", self.cfg.api_tokens_per_day)
        if not limit:
            return
        midnight = time.time() // 86400 * 86400
        used = self.db.one("SELECT COALESCE(SUM(input+output),0) n FROM usage WHERE key_id=? AND ts>=?", key.id, midnight)
        if used["n"] >= limit:
            wait = int(midnight + 86400 - time.time()) + 1
            raise ApiError(429, "quota_exceeded", f"This key used its {limit} tokens for today (resets at 00:00 UTC).",
                           {"Retry-After": str(wait)})

    @contextmanager
    def concurrent(self, key):
        limit = max(1, key.limits.get("concurrent") or self.cfg.api_concurrent_per_key)
        with self.lock:
            if self.active.get(key.id, 0) >= limit:
                raise ApiError(429, "rate_limited", f"This key already has {limit} answers in progress.",
                               {"Retry-After": "5"})
            self.active[key.id] = self.active.get(key.id, 0) + 1
        try:
            yield
        finally:
            with self.lock:
                self.active[key.id] -= 1
                if not self.active[key.id]:
                    del self.active[key.id]


class Gate:
    """At most `slots` answers at a time, at most `queue` waiting, each for at most `wait_s`. First come, first served."""

    def __init__(self, slots: int, queue: int, wait_s: float):
        self.slots, self.queue, self.wait_s = slots, queue, wait_s
        self.busy = 0
        self.waiting: list[object] = []
        self.cond = threading.Condition()
        self.closed = False

    def acquire(self):
        me = object()
        with self.cond:
            if self.closed:
                raise ApiError(503, "overloaded", "The server is shutting down.", {"Retry-After": "10"})
            if self.busy < self.slots and not self.waiting:
                self.busy += 1
                return
            if len(self.waiting) >= self.queue:
                raise ApiError(503, "overloaded", "Too many questions are waiting for the language model.",
                               {"Retry-After": "10"})
            self.waiting.append(me)
            try:
                ready = self.cond.wait_for(lambda: self.closed or (self.busy < self.slots and self.waiting[0] is me),
                                           self.wait_s)
                if not ready or self.closed:
                    raise ApiError(503, "overloaded", "The language model stayed busy for too long.", {"Retry-After": "10"})
                self.busy += 1
            finally:
                self.waiting.remove(me)
                self.cond.notify_all()

    def release(self):
        with self.cond:
            self.busy -= 1
            self.cond.notify_all()

    def close(self, grace_s: float = 0) -> bool:
        """Refuse new work and wait for running answers. True if all finished in time."""
        with self.cond:
            self.closed = True
            self.cond.notify_all()
            return self.cond.wait_for(lambda: self.busy == 0, grace_s)
