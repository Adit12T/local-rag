import os
import typing
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    paths: list[Path]
    extensions: set[str]
    ignore: set[str]
    max_file_mb: float = 20

    # Model provider: ollama (local, default) | openai (any OpenAI-compatible API)
    provider: str = "ollama"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""                # or the OPENAI_API_KEY environment variable

    # Vector store: sqlite (one file on disk, default) | pgvector (Postgres, e.g. Supabase)
    vector_store: str = "sqlite"
    pgvector_url: str = ""                  # or the SUPABASE_DB_URL environment variable
    pgvector_namespace: str = "default"     # lets several installs share one database

    # Ollama
    ollama_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    chat_model: str = "llama3.2"
    embed_query_prefix: str | None = None   # None = pick automatically for the model
    embed_doc_prefix: str | None = None
    num_ctx: int = 8192
    temperature: float = 0.1

    # Chunking
    chunk_chars: int = 1200
    chunk_overlap: int = 150
    code_chunk_chars: int = 2400

    # Retrieval
    retrieval_mode: str = "hybrid"          # hybrid | dense | keyword
    candidates: int = 30                    # per retriever, before fusion / reranking
    rrf_k: int = 60
    top_k: int = 6
    max_per_file: int = 3
    rerank: str = "auto"                    # auto | on | off
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    rerank_revision: str = ""               # pin a Hugging Face revision for cross-encoder:<model>
    lab_rerank_models: list[str] = field(default_factory=list)  # extra rerankers to compare in Search Lab
    fusion: str = "rrf"                     # rrf | convex (min-max normalised scores, weighted by fusion_alpha)
    fusion_alpha: float = 0.5               # convex: weight of the dense (vector) side, 0-1
    adaptive_fusion: bool = True            # lean on keywords for codes/identifiers/quotes, on vectors for questions
    mmr_lambda: float = 0.0                 # 0 = off; e.g. 0.7: trade relevance against near-duplicate chunks
    rerank_min_score: float = 0.01          # abstain below this (reranker installed)
    min_dense_score: float = 0.25           # abstain below this when there is no keyword hit (no reranker)
    ocr: str = "auto"                       # auto | on | off (scanned PDF pages)
    multimodal: bool = True                 # tables (DOCX, XLSX, CSV, HTML, Markdown, PDF) as row chunks + SQL
    vision_model: str = ""                  # e.g. granite3.2-vision:2b: describe images (background, cached)
    max_images_per_file: int = 20
    min_image_kb: float = 8                 # smaller embedded images (icons, bullets) are skipped

    # Corrective RAG
    corrective: bool = True                 # grade retrieval; retry weak (ambiguous) results
    crag_correct_score: float = 0.5         # reranker score at/above which retrieval counts as correct
    crag_correct_dense: float = 0.6         # same, by vector similarity, when no reranker is installed
    max_corrective_retries: int = 1
    hyde: bool = False                      # also search with a hypothetical answer passage when ambiguous
    expand_neighbors: int = 1               # add adjacent chunks from the same section
    context_chars: int = 12000              # budget for all source text sent to the model
    refine_strips: bool = True              # drop irrelevant sentences inside chunks (needs the reranker)
    strip_min_score: float = 0.01

    # Agentic RAG
    router: str = "auto"                    # auto | llm | heuristic | off
    max_sub_queries: int = 3
    iterate: str = "auto"                   # auto | on | off: extra retrieval rounds for multi-part questions
    max_rounds: int = 2
    max_context_chunks: int = 8
    agent_mode: str = "auto"                # auto (on unless the chat model is 3B or smaller) | on | off
    agent_max_steps: int = 6
    self_correct: bool = True               # verification found unsupported claims: search for them, then rewrite

    # Answer verification
    verify: str = "auto"                    # auto | llm | guardian | minicheck | off
    verify_model: str = ""                  # empty: granite4.1-guardian:8b for guardian, bespoke-minicheck for minicheck
    verify_regenerate: bool = True
    verify_threshold: float = 0.34          # regenerate once if more than this share of sentences is unsupported

    # Web search fallback (off: queries about private files would leave the machine)
    web_search: bool = False
    searxng_url: str = ""
    web_max_results: int = 3

    # Chat
    rewrite_queries: bool = True
    history_turns: int = 6
    log_queries: bool = True
    save_chats: bool = True
    uploads: bool = True                    # upload documents in the chat UI (stored in data_dir/uploads)

    # Auto-update
    debounce_seconds: float = 1.5
    rescan_minutes: float = 10
    watch_polling: bool = False             # poll for changes instead of OS events (network drives, some Docker mounts)

    # Guardrails (all modes) and the Support chatbot
    guard_retrieved: str = "auto"           # auto (support: drop, ask: flag) | drop | flag | off: injected instructions in documents
    guard_pii: str = "redact"               # support input: redact | block | off
    guard_model: str = ""                   # e.g. granite3-guardian:2b (Apache 2.0): harm + jailbreak check on support input
    guard_presidio: bool = False            # also use Microsoft Presidio for names/locations (pip install presidio-analyzer)
    guard_extra_patterns: list[str] = field(default_factory=list)  # more regexes that mark prompt injection
    support_name: str = "Support assistant"
    support_greeting: str = "Hi! Ask me anything about our products and policies."
    support_topics: list[str] = field(default_factory=list)  # e.g. [billing, shipping, account access]; empty = the indexed docs
    support_faq: str = ""                   # YAML file of {q, a} canned answers (seeds the editor in the Support tab)
    support_faq_threshold: float = 0.85     # cosine similarity needed to give a canned answer (no model call)
    support_topic_threshold: float = 0.35   # below this (and nothing found in the docs) the question is off-topic
    support_handoff_after: int = 2          # consecutive "not found" answers before offering a human
    support_webhook: str = ""               # optional URL that receives new handoff tickets (JSON POST)
    support_escalation_message: str = "I've passed this to our team. Someone will get back to you."

    # Research assistant (Research tab)
    research_model: str = ""                # e.g. qwen3:8b for planning and writing; empty = chat_model

    # Chat with your database (Data tab)
    databases: list[dict] = field(default_factory=list)  # [{name, url | url_env | csv, groups, tables, hidden_columns}]
    sql_model: str = ""                     # e.g. qwen2.5-coder:7b; empty = chat_model
    sql_timeout_s: float = 15
    sql_retries: int = 2                    # self-correction attempts after a refused or failing query
    sql_row_limit: int = 200

    # Access control (enterprise knowledge base): local users, groups, per-folder rules
    access_control: bool = False
    default_groups: list[str] = field(default_factory=lambda: ["all"])  # files that match no rule
    access_rules: list[dict] = field(default_factory=list)  # [{path: ~/docs/hr, groups: [hr]}]; seeds the admin UI
    session_hours: float = 12
    session_idle_minutes: float = 120

    # Production API (/v1): API keys, limits, background ingestion, OpenAI-compatible chat
    api: bool = True                        # every /v1 call needs a key, so it is closed until you create one
    api_generation_slots: int = 1           # answers generated at the same time (match OLLAMA_NUM_PARALLEL)
    api_queue_size: int = 16                # requests that may wait for a slot; more get 503 + Retry-After
    api_queue_wait_s: float = 30
    api_request_timeout_s: float = 300
    api_requests_per_minute: int = 120      # per key
    api_tokens_per_day: int = 500000        # per key, input + output (0 = no limit)
    api_concurrent_per_key: int = 2
    api_max_output_tokens: int = 2048
    api_cache_ttl_s: float = 600            # identical question, same access, unchanged documents (0 = off)
    webhook_allow_hosts: list[str] = field(default_factory=list)  # private hosts webhooks may call, e.g. [localhost]

    # Server
    data_dir: Path = Path("./rag_data")
    host: str = "127.0.0.1"
    port: int = 8000
    auth_token: str = ""
    allowed_hosts: list[str] = field(default_factory=list)
    # Allows a non-loopback host without auth_token. Only for a container whose published
    # port is bound to 127.0.0.1 on the machine running it (see docker-compose.yml).
    allow_unauthenticated_bind: bool = False


ENV_PREFIX = "RAG_"
_TRUE, _FALSE = {"1", "true", "yes", "on"}, {"0", "false", "no", "off", ""}


def _env_value(name: str, raw: str, kind):
    if kind is bool:
        if raw.strip().lower() in _TRUE:
            return True
        if raw.strip().lower() in _FALSE:
            return False
        raise SystemExit(f"{ENV_PREFIX}{name.upper()} must be true or false, not {raw!r}")
    if kind in (int, float):
        try:
            return kind(raw)
        except ValueError:
            raise SystemExit(f"{ENV_PREFIX}{name.upper()} must be a number, not {raw!r}") from None
    return raw


def env_overrides(environ=None) -> dict:
    """Settings from RAG_<SETTING> environment variables, e.g. RAG_OLLAMA_URL or RAG_PORT.

    List settings (RAG_PATHS, RAG_EXTENSIONS, RAG_IGNORE, RAG_ALLOWED_HOSTS) are comma-separated.
    Used by the Docker image; they win over config.yaml.
    """
    environ = os.environ if environ is None else environ
    hints = typing.get_type_hints(Config)
    out = {}
    for name in [f.name for f in fields(Config)]:
        raw = environ.get(ENV_PREFIX + name.upper())
        if raw is None:
            continue
        kind = hints[name]
        if name in ("paths", "extensions", "ignore", "allowed_hosts", "default_groups", "lab_rerank_models",
                    "support_topics", "guard_extra_patterns", "webhook_allow_hosts"):
            out[name] = [v.strip() for v in raw.split(",") if v.strip()]
        elif name == "data_dir":
            out[name] = raw
        elif name in ("access_rules", "databases"):
            continue  # structured; config.yaml or the admin UI only
        elif kind in (bool, int, float, str):
            out[name] = _env_value(name, raw, kind)
        else:  # str | None
            out[name] = raw or None
    return out


def load_config(path: str = "config.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    raw.update(env_overrides())
    paths = [Path(p).expanduser().resolve() for p in raw.pop("paths", None) or []]
    if not paths and raw.get("uploads") is False:
        raise SystemExit(f"{path}: add at least one entry under 'paths:' (or turn on uploads)")
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit("These paths in config.yaml do not exist:\n  " + "\n  ".join(missing))
    exts = {e.lower() if e.startswith(".") else "." + e.lower() for e in raw.pop("extensions", [".txt", ".md"])}
    ignore = set(raw.pop("ignore", []))
    if "data_dir" in raw:
        raw["data_dir"] = Path(raw["data_dir"]).expanduser()
    unknown = set(raw) - {f.name for f in fields(Config)}
    if unknown:
        raise SystemExit(f"{path}: unknown setting(s): {', '.join(sorted(unknown))}")
    # YAML 1.1 reads an unquoted `on`/`off` as a boolean; map it back to the mode string.
    for name in ("rerank", "ocr", "iterate", "router", "verify", "agent_mode"):
        if isinstance(raw.get(name), bool):
            raw[name] = "on" if raw[name] else "off"
    cfg = Config(paths=paths, extensions=exts, ignore=ignore, **raw)
    if cfg.retrieval_mode not in ("hybrid", "dense", "keyword"):
        raise SystemExit("retrieval_mode must be hybrid, dense or keyword")
    for name in ("rerank", "ocr", "iterate", "agent_mode"):
        if getattr(cfg, name) not in ("auto", "on", "off"):
            raise SystemExit(f"{name} must be auto, on or off")
    if cfg.guard_retrieved not in ("auto", "drop", "flag", "off"):
        raise SystemExit("guard_retrieved must be auto, drop, flag or off")
    if cfg.guard_pii not in ("redact", "block", "off"):
        raise SystemExit("guard_pii must be redact, block or off")
    if cfg.support_webhook and not cfg.support_webhook.startswith(("http://", "https://")):
        raise SystemExit("support_webhook must be an http(s) URL")
    cfg.sql_retries = max(0, min(cfg.sql_retries, 3))
    cfg.sql_row_limit = max(1, min(cfg.sql_row_limit, 5000))
    names = [d.get("name") for d in cfg.databases if isinstance(d, dict)]
    if len(names) != len(cfg.databases) or not all(names) or len(set(names)) != len(names) or "documents" in names:
        raise SystemExit("each entry under databases: needs a unique name (and 'documents' is reserved)")
    if cfg.fusion not in ("rrf", "convex"):
        raise SystemExit("fusion must be rrf or convex")
    cfg.fusion_alpha = max(0.0, min(cfg.fusion_alpha, 1.0))
    cfg.mmr_lambda = max(0.0, min(cfg.mmr_lambda, 1.0))
    if cfg.router not in ("auto", "llm", "heuristic", "off"):
        raise SystemExit("router must be auto, llm, heuristic or off")
    if cfg.vector_store == "chroma":  # the default until December 2026; the index is rebuilt once
        cfg.vector_store = "sqlite"
    if cfg.vector_store not in ("sqlite", "pgvector"):
        raise SystemExit(f"vector_store must be sqlite or pgvector, not {cfg.vector_store!r}")
    if cfg.vector_store == "pgvector" and not (cfg.pgvector_url or os.environ.get("SUPABASE_DB_URL")):
        raise SystemExit("vector_store: pgvector needs pgvector_url or the SUPABASE_DB_URL environment variable")
    if cfg.provider not in ("ollama", "openai"):
        raise SystemExit(f"provider must be ollama or openai, not {cfg.provider!r}")
    if cfg.provider == "openai" and cfg.verify in ("guardian", "minicheck"):
        raise SystemExit(f"verify: {cfg.verify} needs a local Ollama model; use verify: llm with provider: openai")
    if cfg.verify not in ("auto", "llm", "guardian", "minicheck", "off"):
        raise SystemExit("verify must be auto, llm, guardian, minicheck or off")
    if cfg.web_search and not cfg.searxng_url.startswith(("http://", "https://")):
        raise SystemExit("web_search needs searxng_url (the address of your SearXNG instance)")
    cfg.api_generation_slots = max(1, min(cfg.api_generation_slots, 32))
    cfg.api_queue_size = max(0, min(cfg.api_queue_size, 30))  # waiting requests hold a worker thread each
    cfg.api_requests_per_minute = max(1, cfg.api_requests_per_minute)
    cfg.api_concurrent_per_key = max(1, cfg.api_concurrent_per_key)
    cfg.max_sub_queries = max(1, min(cfg.max_sub_queries, 5))
    cfg.max_rounds = max(1, min(cfg.max_rounds, 3))
    cfg.max_corrective_retries = max(0, min(cfg.max_corrective_retries, 2))
    cfg.agent_max_steps = max(1, min(cfg.agent_max_steps, 12))
    return cfg
