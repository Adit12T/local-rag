"""Errors as RFC 9457 problem details (application/problem+json), one shape for every /v1 route.

Every problem also carries an `error` member in OpenAI's shape, so OpenAI SDKs show a useful message.
"""
from __future__ import annotations

import json

from fastapi.responses import Response
from pydantic import BaseModel

TITLES = {
    "invalid_request": "The request is not valid", "unauthorized": "A valid API key is required",
    "forbidden": "This key may not do that", "not_found": "Not found", "conflict": "Conflict",
    "too_large": "The request is too large", "rate_limited": "Too many requests",
    "quota_exceeded": "The daily token quota is used up", "overloaded": "The server is busy",
    "model_unavailable": "The language model is not available", "model_error": "The language model failed",
    "timeout": "The answer took too long", "internal": "Internal error",
    "idempotency_mismatch": "The Idempotency-Key was used for a different request",
}
RETRYABLE = {"rate_limited", "overloaded", "model_unavailable", "timeout"}


class Problem(BaseModel):
    """RFC 9457 problem details."""
    type: str
    title: str
    status: int
    detail: str
    code: str
    request_id: str = ""
    retryable: bool = False
    errors: list[dict] | None = None
    error: dict | None = None


class ApiError(Exception):
    def __init__(self, status: int, code: str, detail: str, headers: dict | None = None, errors: list | None = None):
        super().__init__(detail)
        self.status, self.code, self.detail = status, code, detail
        self.headers, self.errors = headers or {}, errors

    def body(self, request_id: str = "") -> dict:
        kind = "rate_limit_error" if self.status == 429 else "server_error" if self.status >= 500 else "invalid_request_error"
        out = {"type": f"urn:local-rag:problem:{self.code}", "title": TITLES.get(self.code, self.code),
               "status": self.status, "detail": self.detail, "code": self.code, "request_id": request_id,
               "retryable": self.code in RETRYABLE,
               "error": {"message": self.detail, "type": kind, "code": self.code, "param": None}}
        if self.errors:
            out["errors"] = self.errors
        return out

    def response(self, request_id: str = "") -> Response:
        return Response(json.dumps(self.body(request_id)), self.status, self.headers, "application/problem+json")


def not_found(what: str = "resource") -> ApiError:
    """Same answer for "does not exist" and "you may not see it"."""
    return ApiError(404, "not_found", f"No such {what}.")
