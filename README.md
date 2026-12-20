# Local RAG

[![CI](https://github.com/Adit12T/local-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Adit12T/local-rag/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Chat with your documents: upload them in the browser, or point the app at folders you choose.
By default everything runs on your machine (Ollama + Chroma + SQLite), and the index updates itself
when files change. Set `provider: openai` to use a hosted OpenAI-compatible API instead
(see [Hosted models](#hosted-models)).

## Modes

One app, one index, one sign-in. Each mode is a tab; a mode is hidden when its optional packages are not installed or the user may not use it.

| Tab | What it does | Who can use it |
|---|---|---|
| **Ask** | Document Q&A with citations. Every `[n]` is checked against its source: the exact supporting quote is found and marked *verified*, *weak*, *unsupported* or *invalid*, with page and line numbers. Uploads and scoped chat. | Everyone |
| **Support** | Support chatbot with guardrails: input rails (prompt injection, PII, secrets, off-topic), retrieved-text injection check, FAQ answers, output rails (PII, system-prompt leaks, ungrounded answers), and hand-off to a person after repeated misses. Nothing is shown before the output rails pass. | Everyone; tickets: `support-agents` group |
| **Search Lab** | Hybrid search + reranking, side by side: BM25 + vectors, weighted RRF or convex fusion, adaptive weights, MMR diversity, FlashRank or cross-encoder reranking. Compare two settings on one query, then save the result as an eval case. | Everyone |
| **Data** | Chat with your database (text-to-SQL): SQLite, CSV/TSV files, tables found in your documents, PostgreSQL, MySQL and SQL Server / Azure SQL. One read-only query, checked before it runs, always shown and editable; charts chosen by code. | Per database (`groups`) |
| **Research** | Agentic research assistant: you approve or edit the plan, then it searches within a budget, collects evidence cards with verbatim quotes, writes each section from them, checks every cited sentence and builds a report you can download (Markdown or Word). Jobs survive restarts. | Everyone (own jobs only) |
| **Code** | Codebase Q&A: tree-sitter symbol index, repo map (PageRank), grep, file reading, find definitions and references, git log and blame. Answers cite `file:line`. | Everyone (readable repos) |
| **Eval** | RAG evaluation dashboard: datasets, runs, side-by-side comparison with bootstrap confidence intervals, retrieval (hit@k, MRR, nDCG, recall), citation and faithfulness metrics, generated cases you review first, and live metrics from thumbs up/down. | Admins and `evaluator` group |
| **Admin** | Enterprise knowledge base with access control: local users and groups, folder rules, audit log with a tamper check. | Admins |

Tables and images (multimodal RAG): tables in CSV, Excel, Word, HTML, Markdown and PDF are indexed whole and row by row, and can be queried in the Data tab; images are captioned by a local vision model (`vision_model`) and become searchable.

## Features

**Retrieval quality**
- **Hybrid search**: BM25 keyword search (SQLite FTS5) and vector search (Chroma), merged with
  reciprocal rank fusion. Exact terms such as error codes, class names and IDs are found as
  reliably as paraphrased questions.
- **Optional cross-encoder reranking** (FlashRank, ONNX, no PyTorch) over the fused candidates.
- **Follow-up rewriting**: "and on Windows?" is rewritten into a standalone search query using
  the conversation, and the rewritten query is shown in the UI.
- **"Not found" instead of guessing**: when nothing retrieved looks relevant, the model is not
  called and the closest matches are listed.
- **Structure-aware chunking**: Markdown by heading, Python by function/class, Java, Kotlin,
  JS/TS, C#, Go, C/C++ and Rust by type and method (`class OrderService › cancelExpiredOrders()`),
  PDF by page, Word by heading style. Each chunk is embedded with a `File: path › Section`
  header so it keeps its context.
- **Optional OCR** for scanned PDF pages (RapidOCR, fully local; only pages without a text layer are OCR'd).
- **Correct embedding prefixes** for nomic-embed-text, mxbai-embed-large and qwen3-embedding.
- **Filters** by folder and file type, and at most `max_per_file` chunks from one file.
- **Small-to-big context**: a matched chunk pulls in its neighbours from the same section
  (`expand_neighbors`), and long prose chunks are trimmed to the sentences that match the question
  when the reranker is installed (`refine_strips`). A character budget (`context_chars`) caps the prompt.

**Corrective and agentic retrieval**
- **Corrective RAG**: every search is graded `correct`, `ambiguous` or `incorrect` from the reranker
  score (or vector similarity when no reranker is installed). Ambiguous results trigger one retry with
  an alternative query (and HyDE if `hyde: true`). Incorrect results are not sent to the model at all:
  the answer is "not found" and the closest matches are only shown.
- **Query planning**: simple questions use a heuristic route; comparisons and multi-part questions are
  split into up to `max_sub_queries` sub-queries (structured output, with a heuristic fallback). Small
  chat models (3B and below, e.g. `llama3.2`) keep the LLM planner and verifier off under `auto`.
- **Agentic RAG** (`agent_mode: auto`, the default): after the first graded search, the chat model
  decides what else it needs. It can call read-only tools (`search`, `keyword_search`, `read_file`,
  `list_folder`) and calls `finish` when it has enough, for up to `agent_max_steps` steps. It sees the
  first search's results and grade, and the sub-questions from the planner.
  - Tools are limited to your configured folders and to the folder and file-type filters set in the UI.
  - The "not found" decision comes from the grades of the searches only. A file the agent read does not
    make an unrelated question answerable.
  - The agent only collects sources; the answer is still written by the normal grounded prompt.
  - `auto` turns the agent on unless the chat model is 3B or smaller. If the model cannot call tools,
    the app falls back to the standard pipeline and stops trying.
- **Iterative retrieval** (when the agent is off): the model judges whether the evidence is sufficient;
  if not, it searches again for what is missing, up to `max_rounds`, and stops when a round adds nothing.
- **Self-correction** (`self_correct: true`): when verification finds unsupported statements, the app
  searches for each of them (up to 3), adds what it finds to the sources, and rewrites the answer once.

**Answer verification**
- Each answer sentence is checked against the sources it cites: unsupported sentences and wrong
  citation numbers are flagged in the UI. Judged by the chat model (`verify: llm`), by IBM Granite
  Guardian through Ollama (`verify: guardian`, Apache 2.0, `ollama pull granite4.1-guardian:8b`), or by
  `bespoke-minicheck` (`verify: minicheck`, non-commercial licence). At most one rewrite is attempted.

**Opt-in web search**
- Off by default. With `web_search: true` and your own SearXNG instance (`searxng_url`), the UI offers a
  button that searches the exact query you approve. Web results are untrusted and marked as such.

**Indexing**
- Reads only the paths you allow; symlinks that lead outside them are not followed.
- Automatic updates on create, edit, delete, rename and move, plus a sync at every start and a periodic rescan.
- Content-hash change detection and an embedding cache: unchanged text is never re-embedded,
  so renames and restarts are cheap.
- The keyword index and file manifest change in one transaction; an interrupted update is repaired on the next sync.

**Document chat**
- Upload documents in the chat (the **Documents** panel, or drop files anywhere on the page). They are
  indexed at once and selected, so the next question is answered from them only.
- Select one or more documents (uploaded or from your folders) to limit the chat to them. Clear the
  selection, or click **All files**, to search everything again.
- **Summarize** and **Key points** read passages spread over the whole selected document (start to end),
  not only the passages that match the words of the question.
- Uploaded files are kept in `rag_data/uploads` and can be deleted from the panel. Files in your folders
  are never deleted by the app. Set `uploads: false` to turn uploads off.

**Chat**
- Conversations are saved (`rag_data/chats.sqlite`) and can be reopened or deleted from the UI.
  Set `save_chats: false` to keep nothing.

**Safety and operations**
- Sources are passed to the model as delimited, untrusted data, with instructions not to follow anything written inside them.
- Host-header check (blocks DNS-rebinding attacks on the localhost API), optional access token,
  and a refusal to listen on a non-loopback address without a token.
- Same-origin check on every write request: a web page you visit cannot upload documents to this
  server or send it questions.
- Query log (`rag_data/queries.jsonl`) with the retrieved chunks and per-stage scores and timings.
- `python -m rag.eval` measures hit@k and MRR per retrieval mode on your own questions.

## Setup

1. Install [Ollama](https://ollama.com) and pull the two models:

   ```
   ollama pull nomic-embed-text
   ollama pull llama3.2
   ```

2. Install the Python dependencies (Python 3.10+):

   ```
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   pip install -r requirements-rerank.txt   # optional: reranker (downloads a ~34 MB model once)
   pip install -r requirements-ocr.txt      # optional: OCR for scanned PDFs (models are bundled)
   ```

3. Edit `config.yaml` and list the folders/files it may read under `paths:`.

4. Run it and open http://127.0.0.1:8000

   ```
   python -m rag
   ```

## Hosted models

Local Ollama is the default. Any OpenAI-compatible API works too: OpenAI, Azure OpenAI (v1 endpoint), or a
LiteLLM / vLLM gateway. Retrieval, grading, planning, the agent and verification are the same; only the model client changes.

```yaml
provider: openai
openai_base_url: https://api.openai.com/v1        # Azure: https://<resource>.openai.azure.com/openai/v1
embed_model: text-embedding-3-small
chat_model: gpt-5-mini
```

```bash
OPENAI_API_KEY=sk-... python -m rag
# or without editing config.yaml:
RAG_PROVIDER=openai RAG_EMBED_MODEL=text-embedding-3-small RAG_CHAT_MODEL=gpt-5-mini OPENAI_API_KEY=sk-... python -m rag
```

- **Privacy.** Hosted mode sends document chunks and questions to the provider, and the app logs a warning
  at start-up. Use it only for files you are allowed to send there.
- **Switching provider or embedding model rebuilds the index,** because vectors from different models are not comparable.
- **Verification** uses `verify: llm` with a hosted provider. Granite Guardian and MiniCheck are local Ollama models,
  so `verify: guardian` / `minicheck` with `provider: openai` is rejected at start-up.
- The Docker Compose files are built around local Ollama (they pull its models), so run hosted mode with `python -m rag`.
- Structured output uses JSON Schema where the endpoint supports it and falls back to JSON mode otherwise.
  Tool calls are translated to the OpenAI format at the client boundary, so the agent code is unchanged.

## Vector store: Chroma or Postgres (Supabase)

The default store is Chroma on disk. `vector_store: pgvector` keeps chunks and vectors in Postgres with
pgvector instead, for example a Supabase project: no vector database on your disk or in the container,
managed backups, and one database for several installs (`pgvector_namespace` keeps them apart).

```bash
pip install -r requirements-pgvector.txt
SUPABASE_DB_URL="postgresql://postgres.<ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres" \
RAG_VECTOR_STORE=pgvector python -m rag
```

- Tables are created on first use and sized to the embedding model (`rag_chunks_d768`, `rag_chunks_d1536`, ...)
  with an HNSW cosine index. Changing the embedding model starts a new table; changing index settings clears the namespace.
- **Row Level Security is on with no policies,** so the chunk text is never readable through Supabase's public
  Data API (publishable / anon key). Only the direct connection string can read it: keep it secret.
- Keyword search (FTS5), the file manifest and the embedding cache stay in the local SQLite file. A fresh
  machine therefore indexes and embeds its files again (rows are upserted, not duplicated).
- Tested in CI against `pgvector/pgvector:pg17` set up like Supabase (extension in the `extensions` schema),
  and the SQL was checked on a live Supabase project.

## Run it with Docker

Needs only Docker (Docker Desktop on macOS/Windows). Ollama runs in its own container and the
two models are pulled on the first start (a few GB, kept in a volume).

```
RAG_DOCS=~/Documents/notes docker compose up -d
```

Open http://127.0.0.1:8000. Follow the first start with `docker compose logs -f ollama-pull rag`.

| Variable | Default | Meaning |
|---|---|---|
| `RAG_DOCS` | `./sample-docs` | Folder to chat with, mounted read-only at `/docs` |
| `RAG_CHAT_MODEL` / `RAG_EMBED_MODEL` | `llama3.2` / `nomic-embed-text` | Models to pull and use |
| `RAG_WATCH_POLLING` | `false` | Set `true` if edits on the host are not picked up (some Docker Desktop setups) |
| `RAG_AUTH_TOKEN` | empty | Set it before publishing the port beyond 127.0.0.1 |
| `RAG_PORT_PUBLISHED` | `8000` | Port on this machine |

More than one folder: add more mounts under `/docs` in `docker-compose.yml`
(for example `- ~/projects:/docs/projects:ro`); everything under `/docs` is indexed.

Variants:

```
# Use the Ollama already installed on this machine (faster on a Mac: Docker cannot use its GPU)
docker compose -f docker-compose.yml -f docker-compose.host-ollama.yml up -d rag

# NVIDIA GPU on Linux (NVIDIA Container Toolkit installed)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d

# Image without the reranker (smaller)
RAG_RERANK_INSTALL=false docker compose build rag
```

How the container stays safe:

- Your folder is mounted read-only; the index lives in the `rag-data` volume.
- The app runs as a non-root user.
- Inside the container it listens on 0.0.0.0, but the port is published on `127.0.0.1` only, so
  nothing on your network can reach it. That is the only case `RAG_ALLOW_UNAUTHENTICATED_BIND` is
  meant for; without it the app still refuses a non-loopback address unless `auth_token` is set.
- The Host-header check still blocks DNS-rebinding attacks.

Every `config.yaml` setting can be overridden with an environment variable named `RAG_<SETTING>`
(for example `RAG_TOP_K=8`). To tune many settings, mount your own copy of `config.yaml` at
`/app/config.yaml` (commented line in `docker-compose.yml`).

`docker compose down` stops everything; `docker compose down -v` also deletes the index and the models.

## How a question is answered

```
question ──(history?)──> rewrite to standalone query ──> plan (simple / multi-part, sub-queries)
                                                              │
              ┌───────────────────────────────┴───────────────────────────────┐
        vector search (Chroma)                                 keyword search (FTS5 BM25)
              └───────────────────────────────┬───────────────────────────────┘
                              RRF over all queries (top 30 each)
                                              │
                 grade: correct / ambiguous / incorrect (reranker or similarity)
                    │ incorrect → "not found" + closest matches (model not called)
                    │ ambiguous → one retry (alternative query, HyDE if on)
                                              │
                 agent (default): search / read_file / list_folder ... finish
                 (agent off: sufficient? ── no ──> search for what is missing)
                                              │
                 neighbours + refined strips, cap per file, context budget
                                              │
                 answer with [n] citations (streamed)
                                              │
                 verify each sentence against its sources
                    │ problems → search for the unsupported statements → one rewrite
```

Each step is shown in the UI under "Steps", and the verification result under the answer.
Set `router`, `verify`, `iterate`, `corrective` or `agent_mode` in `config.yaml` to turn stages off.

## How access works

- Only the entries under `paths:` and the upload folder (`rag_data/uploads`) are read. Folders are
  read recursively. With uploads on, `paths:` can be empty.
- Uploads must have a type in `extensions:` and be at most `max_file_mb` (10 files per upload).
  File names are cleaned (no folders, no hidden files), and a file never overwrites another.
- Names in `ignore:` (`.git`, `node_modules`, `target`, ...) are skipped, as are
  file types not in `extensions:` and files over `max_file_mb`.
- Removing a path from `config.yaml` removes its content from the index on the next start.
- The server listens on 127.0.0.1 only by default. To reach it from another device, set `host`,
  turn on `access_control` (or set an `auth_token`), and add the name you browse to under `allowed_hosts`.

## Access control (multi-user)

Off by default: one local user, as before. To share the app inside a team:

```
access_control: true
default_groups: [all]                       # groups that may read files no rule covers
access_rules:
  - {path: ~/docs/hr, groups: [hr]}         # the longest matching path wins
  - {path: ~/docs/eng, groups: [eng]}
```

```
python -m rag users add alice --groups eng,hr --admin    # asks for the password (10 characters or more)
python -m rag users add bob --groups eng
python -m rag users list | groups bob eng,support-agents | disable bob | passwd bob | delete bob
python -m rag users verify-audit                          # checks the audit log has not been edited
```

- Every chunk carries the groups of its file, and the search filters by them **before** ranking, in
  Chroma, pgvector and the keyword index. A user never gets text, titles, file names, counts or
  "closest matches" from a file they may not read, in any tab or agent tool.
- Each user's uploads are private to them. Saved chats and research jobs belong to their owner.
- Passwords are hashed with Argon2id. Sessions are server-side (HttpOnly, SameSite=Strict cookie,
  idle and absolute timeouts), every write needs a CSRF token, and wrong passwords are slowed down
  per address (a stranger cannot lock a real user out).
- Admins change users and rules in the Admin tab too; a rule change re-labels the index in place.
- `auth_token` still works for scripts; it acts as an admin.

## How auto-update works

| What happens                         | What the RAG does                                   |
|--------------------------------------|-----------------------------------------------------|
| File created or edited               | Re-indexed ~1.5 s after it stops changing           |
| File deleted, renamed or moved       | Old chunks removed; new location indexed            |
| Folder added or deleted              | Whole subtree indexed / removed                     |
| Changes made while the app was off   | Caught by the sync that runs at every start         |
| A missed event (e.g. network drive)  | Caught by the full rescan every `rescan_minutes`    |

The **Activity** button in the UI shows recent index changes, including files with no
extractable text (for example scanned PDFs). **Rescan** forces a full check.

## Tuning

All settings are in `config.yaml`, with comments. The ones that matter most:

| Setting | Default | Notes |
|---|---|---|
| `retrieval_mode` | `hybrid` | `dense` or `keyword` to compare |
| `candidates` / `top_k` | 30 / 6 | Pool per retriever / chunks sent to the model |
| `rerank` | `auto` | Uses the reranker when `flashrank` is installed |
| `ocr` | `auto` | OCRs scanned PDF pages when the OCR packages are installed; installing them rebuilds the index |
| `rerank_min_score`, `min_dense_score` | 0.01, 0.25 | "Not found" thresholds. Starting values: calibrate them with the eval script |
| `chunk_chars` / `code_chunk_chars` | 1200 / 2400 | Changing these rebuilds the index |
| `embed_model`, `chat_model` | `nomic-embed-text`, `llama3.2` | Any models you have pulled; a new embedding model rebuilds the index |
| `num_ctx` | 8192 | Lower it on low-memory machines |
| `fusion` | `rrf` | `rrf` or `convex`; `adaptive_fusion` leans on keywords for IDs and codes, on vectors for questions |
| `mmr_lambda` | 1.0 | Below 1 trades relevance for variety in the results |
| `guard_*`, `support_*` | see config | Which rails run, PII handling (`redact` or `block`), hand-off after N misses |
| `databases` | `[]` | `{name, url, groups}`; URLs may use `${ENV_VAR}` so passwords stay out of the file |
| `sql_model`, `research_model`, `vision_model` | empty | Models for SQL, research and image captions; empty = `chat_model` (no captions without `vision_model`) |
| `multimodal` | `auto` | Tables and images; installing `requirements-multimodal.txt` rebuilds the index |

### Measuring instead of guessing

Put 20-50 real questions in `eval/golden.yaml`, each with the file that holds the answer, then:

```
python -m rag.eval eval/golden.yaml
```

It prints hit@1 / hit@5 / hit@10 and MRR for dense, keyword, hybrid and (if installed)
hybrid + rerank, plus the lowest top score among your answerable questions, which is the
number to set the "not found" threshold below.

`GET /api/search?q=...&mode=hybrid` returns raw retrieval results with every score, for debugging.

## Limits

- The corrective, planning, verification and agent features were tested with a deterministic stand-in
  for Ollama (`tests/fake_ollama.py`). Answer quality with real models, the reranker's score scale and the
  default thresholds still need checking on your own files and questions (`python -m rag.eval --answers`).
- `bespoke-minicheck` is licensed CC BY-NC (non-commercial only), so it is never chosen automatically.
  For a dedicated checker you can use commercially, choose `verify: guardian` (Granite Guardian, Apache 2.0).
- The agent and the LLM planner need a chat model that can call tools well (qwen3:4b or larger is a
  reasonable start). With the default `llama3.2` (3B), `agent_mode: auto` keeps the agent off. Set
  `agent_mode: on` to force it.
- The agent adds model calls: about one per tool step (up to `agent_max_steps`) before the answer.
- Unquoted `on`/`off` in YAML are read as booleans; the loader maps them back to the mode names.
- Without the OCR packages, scanned PDFs show up in Activity as "no extractable text". OCR covers
  PDFs only (not standalone image files) and is slow on large scans (roughly a second or more per page on CPU).
- The brace-language splitter is a lightweight scanner, not a parser. If a file's braces do not
  balance by its rules, that file falls back to size-based splitting.
- The reranker and the default OCR models are English-centric.
- The new modes (citations, support, search lab, data, research, code, eval, access control) were tested
  with the stand-in model, a scripted model, SQLite, DuckDB and a local PostgreSQL 16, and in headless
  Chromium. Not tested here: real Ollama models for these modes, real MySQL and SQL Server servers
  (only their query checks and SQL dialects), vision models, and the cross-encoder reranker download.
- Text-to-SQL needs a model that writes SQL well (qwen2.5-coder:7b or larger). Small models often fail;
  the app then says so and shows the error, it does not guess. Give each database a read-only account
  anyway: the app's own checks are a second line, not the only one.
- The research assistant with a 3B model uses a fixed outline and quote-based evidence; reports are
  plainer. Web research needs `web_search: true` and your own SearXNG.
- Guardrails are pattern- and model-based. They reduce prompt injection and data leaks; they do not
  make them impossible. Keep access control for anything that must stay private.
- Known upstream issues (no fixed versions yet, December 2026): chromadb CVE-2026-45829/45830/45831/45833
  affect Chroma's **server** API, which this app does not run (it uses Chroma embedded, with no port);
  orjson CVE-2026-111182/111186/111189/120506 affect orjson, which only chromadb uses. For a shared,
  multi-user install, `vector_store: pgvector` avoids loading both.

## Test

```
pip install -r requirements.txt pytest httpx
python -m pytest -q tests
```

`tests/test_rag.py` covers chunking, indexing, hybrid search, the watcher, the API and the security
checks. `tests/test_openai_client.py` covers the hosted provider against a local server that speaks the
OpenAI format: embeddings, streaming, structured output with fallback, and tool-call translation. `tests/test_pipeline.py` covers grading, retries, planning, iteration, self-correction, the agent's path
limits, verification, web search and the API limits. `tests/test_documents.py` covers uploads, document
selection, summaries, deletion and the upload safety checks. `tests/test_docker_config.py` covers the Docker
settings: `RAG_*` overrides and the polling watcher. `test_access.py` (users, sessions, CSRF, throttling, ACL in every path, a canary file that must never leak),
`test_citations.py`, `test_search_lab.py`, `test_support.py` (rails, PII, hand-off, nothing streamed before
the rails), `test_sql.py` (read-only checks, write and file-access attempts refused, timeouts; PostgreSQL
when a local server is available), `test_code.py`, `test_media.py`, `test_research.py` and `test_evals.py`
cover the modes. All of them run against fakes (no Ollama needed).
To exercise the whole app against the stand-in model:
`python tests/fake_ollama.py 11500` in one terminal, then point `ollama_url` at it and run `python -m rag`.

Two more checks run in CI:

- **Browser test** of saved chats (create, follow up, new chat, reload, reopen, continue, delete) in
  headless Chrome against the stand-in model: start `python tests/fake_ollama.py 11500` and
  `python -m rag -c tests/ui/config.yaml`, then `cd tests/ui && npm install && npm test`.
- **Real Ollama smoke test** (`.github/workflows/real-ollama.yml`): installs Ollama, pulls
  `nomic-embed-text`, `qwen2.5:1.5b` and `granite4.1-guardian:8b`, and checks Granite Guardian's
  verdicts, indexing with real embeddings, retrieval, a streamed answer, verification and saved chats.
  Run it on your own machine with `python tests/real_ollama_smoke.py` once those models are pulled.

## Layout

```
config.yaml              allowed paths and settings

rag/                     the application
  Indexing      loaders.py        text extraction and structure-aware chunking (Markdown, Python, brace languages)
                ocr.py            optional OCR for scanned PDF pages
                index.py          incremental indexer, hybrid retrieval, fusion, abstention
                store.py          SQLite: file manifest, FTS5 keyword index, embedding cache
                watcher.py        file watcher, debounce, periodic rescan
  Answering     pipeline.py       traditional, corrective and agentic flow (grading, planning, iteration, context)
                reranker.py       optional FlashRank reranker
                verify.py         sentence-level answer verification and citation checks
                agent.py          agentic retrieval: read-only, path- and filter-bounded tools
                websearch.py      opt-in SearXNG client
                pgvector_store.py optional Postgres + pgvector store (e.g. Supabase), same calls as Chroma
  Models        ollama_client.py  local Ollama: embeddings (with task prefixes), streaming chat, structured output
                openai_client.py  hosted OpenAI-compatible APIs, same interface
  App           server.py         FastAPI app: chat, query rewriting, security, query log
                chats.py          saved conversations
                config.py         settings, RAG_* environment overrides, validation
                static/           UI: index.html, app.css, js/ (one file per tab, no inline script)
  Quality       eval.py           golden-set retrieval and answer evaluation (CLI)
                evals.py, eval_api.py   eval store, metrics, runs, comparison (Eval tab)
  Access        access.py         groups, path rules, ACL labels
                auth.py           users, Argon2id, sessions, throttle, audit log
                admin_api.py      Admin tab API
                context.py        shared app state for the mode modules
  Modes         citations.py      exact-quote citation checks, page and line locations
                search_lab.py     Search Lab API
                guard.py          guardrails: injection, PII, secrets, output rails
                support.py        support chatbot, FAQ, tickets, hand-off
                sql.py, sql_api.py      text-to-SQL: checks, read-only sources, schema linking, charts
                research.py, research_api.py   research jobs: plan, budget, evidence, report
                codeindex.py, code_api.py      code symbols, repo map, grep, git; Code tab agent
                media.py          tables and images: extraction, captions, assets

eval/                    golden questions for rag.eval
tests/                   pytest suites, the stand-in model (fake_ollama.py), real-Ollama smoke test, browser test (ui/)
sample-docs/             what the container indexes until you set RAG_DOCS
Dockerfile               app image (Python 3.12, non-root, healthcheck)
docker-compose*.yml      app + Ollama; host-Ollama and GPU variants
```

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright © 2026 Aditya Tripathi.
