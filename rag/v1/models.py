"""Request and response shapes; they also make the OpenAPI document."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt option is an error, not silently ignored


class Turn(Strict):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class QueryBody(Strict):
    question: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    history: list[Turn] = Field(default_factory=list, max_length=50, description="Earlier turns, oldest first")
    collections: list[str] = Field(default_factory=list, max_length=20, description="Only search these collections")
    documents: list[str] = Field(default_factory=list, max_length=50, description="Only search these documents")
    mode: Literal["ask", "support"] = "ask"
    stream: bool = Field(default=False, description="Server-sent events: meta, sources, delta, replace, citations, done, error")
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    temperature: float | None = Field(default=None, ge=0, le=2)
    include_contexts: bool = Field(default=False, description="Return the text of each source")
    cache: bool = True
    allow_degraded: bool = Field(default=False, description="When the model is down or busy, return matching passages instead of 503")


class Source(BaseModel):
    n: int
    document_id: str
    collection_id: str
    name: str
    heading: str = ""
    page: int | None = None
    lines: list[int] | None = None
    score: float | None = None
    text: str | None = None


class Citation(BaseModel):
    n: int
    status: Literal["verified", "weak", "unsupported", "invalid"]
    quote: str = ""
    score: float = 0
    page: int | None = None
    document_id: str | None = None
    document: str | None = None


class Verification(BaseModel):
    checked: int
    unsupported: int


class TokenUsage(BaseModel):
    input_tokens: int
    output_tokens: int
    estimated: bool = False


class Answer(BaseModel):
    request_id: str
    answer: str
    found: bool = Field(description="false: the documents do not contain the answer")
    sources: list[Source]
    citations: list[Citation]
    verification: Verification | None = None
    usage: TokenUsage
    finish_reason: str
    cached: bool
    degraded: bool


class SearchBody(Strict):
    query: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    collections: list[str] = Field(default_factory=list, max_length=20)
    documents: list[str] = Field(default_factory=list, max_length=50)
    top_k: int = Field(default=6, ge=1, le=50)
    mode: Literal["hybrid", "dense", "keyword"] | None = None
    rerank: bool = True


class SearchResult(BaseModel):
    request_id: str
    results: list[Source]
    grade: Literal["correct", "ambiguous", "incorrect"]
    degraded: bool


class CollectionBody(Strict):
    name: str = Field(min_length=1, max_length=80, pattern=r"\S")
    groups: list[str] | None = Field(default=None, max_length=50, description="Who may read it; default: only you")


class CollectionPatch(Strict):
    name: str | None = Field(default=None, min_length=1, max_length=80, pattern=r"\S")
    groups: list[str] | None = Field(default=None, min_length=1, max_length=50)


class Collection(BaseModel):
    id: str
    name: str
    writable: bool
    groups: list[str] | None = None
    documents: int
    created: float | None = None


class Document(BaseModel):
    id: str
    name: str
    collection_id: str
    size: int
    chunks: int
    modified: float
    indexed: float | None = None


class TextDocument(Strict):
    name: str = Field(min_length=1, max_length=120, description="File name; the extension decides how it is read")
    text: str = Field(min_length=1, max_length=900_000)


class TextDocuments(Strict):
    documents: list[TextDocument] = Field(min_length=1, max_length=50)


class JobDocument(BaseModel):
    name: str
    status: str
    document_id: str | None = None
    detail: str | None = None


class Job(BaseModel):
    id: str
    kind: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    collection_id: str | None = None
    created: float
    started: float | None = None
    finished: float | None = None
    attempts: int
    documents: list[JobDocument]
    error: str | None = None


class FeedbackBody(Strict):
    request_id: str = Field(pattern=r"^req_[0-9a-f]{32}$")
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=1000)


class ResearchBody(Strict):
    question: str = Field(min_length=3, max_length=2000, pattern=r"\S")
    collections: list[str] = Field(default_factory=list, max_length=20)
    max_searches: int = Field(default=24, ge=1, le=60)
    max_minutes: int = Field(default=15, ge=1, le=60)


class Research(BaseModel):
    id: str
    question: str
    status: str
    report: str | None = None
    error: str | None = None
    created: float


class KeyBody(Strict):
    name: str = Field(min_length=1, max_length=80)
    owner: str | None = Field(default=None, max_length=64, description="Default: you")
    scopes: list[str] = Field(default_factory=lambda: ["query", "search", "documents:read"], max_length=20)
    groups: list[str] | None = Field(default=None, max_length=50)
    expires_days: int = Field(default=90, ge=0, le=365, description="0 = never (admins only)")
    requests_per_minute: int | None = Field(default=None, ge=1, le=100000)
    tokens_per_day: int | None = Field(default=None, ge=0, le=10**12)
    concurrent: int | None = Field(default=None, ge=1, le=100)


class Key(BaseModel):
    id: str
    prefix: str
    name: str
    owner: str
    scopes: list[str]
    groups: list[str] | None = None
    limits: dict[str, int]
    created: float
    expires: float | None = None
    last_used: float | None = None
    status: str


class NewKey(Key):
    key: str = Field(description="Shown once")


class WebhookBody(Strict):
    url: str = Field(min_length=8, max_length=500)
    events: list[Literal["job.succeeded", "job.failed"]] = Field(default=["job.succeeded", "job.failed"], min_length=1, max_length=2)


class Webhook(BaseModel):
    id: str
    url: str
    events: list[str]
    created: float
    disabled: bool


class NewWebhook(Webhook):
    secret: str = Field(description="Signing secret, shown once")


class UsageDay(BaseModel):
    day: str
    key_id: str
    requests: int
    errors: int
    cached: int
    input_tokens: int
    output_tokens: int


class CollectionPage(BaseModel):
    data: list[Collection]
    next_cursor: str | None = None


class DocumentPage(BaseModel):
    data: list[Document]
    next_cursor: str | None = None


class JobPage(BaseModel):
    data: list[Job]
    next_cursor: str | None = None


class ChatMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None


class ChatBody(BaseModel):
    """OpenAI chat completions. Options that make no sense here are ignored, except tools and n > 1 (refused)."""
    model: str = Field(default="local-rag", max_length=200)
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    n: int | None = None
    tools: list[Any] | None = None


class EmbeddingBody(BaseModel):
    model: str = Field(default="", max_length=200)
    input: str | list[str]
    encoding_format: Literal["float", "base64"] = "float"
