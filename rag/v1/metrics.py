"""Prometheus metrics. Labels never hold a key, user, question or document: per-key numbers are in /v1/usage."""
from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

FAST = (.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10)
SLOW = (.1, .25, .5, 1, 2.5, 5, 10, 20, 40, 60, 120, 300)


class Metrics:
    def __init__(self):
        r = self.registry = CollectorRegistry()
        self.requests = Counter("rag_requests", "API requests", ["route", "method", "status"], registry=r)
        self.duration = Histogram("rag_request_duration_seconds", "Time to the end of the response", ["route"],
                                  buckets=SLOW, registry=r)
        self.stage = Histogram("rag_stage_duration_seconds", "Time per stage of an answer", ["stage"],
                               buckets=FAST + SLOW[7:], registry=r)
        self.first_token = Histogram("rag_time_to_first_token_seconds", "Request accepted to first answer text",
                                     buckets=SLOW, registry=r)
        self.tokens = Counter("rag_tokens", "Model tokens", ["direction"], registry=r)
        self.cache = Counter("rag_cache_requests", "Answer cache lookups", ["result"], registry=r)
        self.answers = Counter("rag_answers", "Answers by outcome",
                               ["outcome"], registry=r)  # answered | not_found | blocked | degraded | cancelled | error
        self.citations = Counter("rag_citations", "Citations by check result", ["status"], registry=r)
        self.score = Histogram("rag_retrieval_best_score", "Best retrieval score per question",
                               buckets=(.01, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1), registry=r)
        self.rejected = Counter("rag_rejected", "Requests refused before any work", ["reason"], registry=r)
        self.jobs = Counter("rag_jobs", "Finished background jobs", ["kind", "status"], registry=r)
        self.webhooks = Counter("rag_webhook_deliveries", "Webhook delivery attempts", ["result"], registry=r)
        self.active = Gauge("rag_inflight_generations", "Answers being generated", registry=r)
        self.queue = Gauge("rag_queue_depth", "Requests waiting for the model", registry=r)
        self.queued_jobs = Gauge("rag_jobs_queued", "Background jobs waiting", registry=r)
        self.documents = Gauge("rag_documents", "Indexed files", registry=r)
        self.model_up = Gauge("rag_model_available", "1 when the model server answers", registry=r)

    def text(self) -> bytes:
        return generate_latest(self.registry)
