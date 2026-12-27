# Hybrid CRAG Engine

A production-oriented **Corrective Conversational Hybrid RAG** engine built with **FastAPI**, **LangGraph**, **LangChain**, **ChromaDB**, **Okapi BM25**, **SQLite Checkpointing**, and **Google Gemini**—complete with a lightweight zero-dependency web UI, real-time SSE streaming, and an automated LLM-as-a-Judge evaluation harness.

---

## Features

- **Hybrid Retrieval (Dense + Sparse + Weighted RRF)**
  - Runs **ChromaDB** HNSW cosine vector search (semantic meaning) and **BM25Okapi** (exact codes, acronyms, IDs) in parallel via `asyncio.gather()`.
  - Merges incompatible score scales using **weighted Reciprocal Rank Fusion (RRF)**:
    `score(doc) = (w_dense / (rrf_k + rank_dense)) + (w_sparse / (rrf_k + rank_sparse))`
  - Single source of truth: ChromaDB persists on disk; BM25 hydrates from ChromaDB at startup and rebuilds atomically under an `asyncio.Lock` on ingest/delete.
- **Corrective RAG (CRAG) State Machine (LangGraph)**
  - **Contextualize**: Resolves pronouns/follow-ups using bounded SQLite chat history (skipped on Turn 1 for 0 ms / 0 tokens).
  - **Retrieve**: Parallel Hybrid Search with optional `doc_id` metadata filtering.
  - **Batched Grade**: Evaluates all candidate chunks in **one** structured-output LLM call (saves latency and quota).
  - **Self-Healing Rewrite Loop**: If zero chunks are relevant, reformulates the query for better BM25 + semantic recall and retries up to `MAX_REWRITES`.
  - **Deterministic Fallback**: Refuses to hallucinate when no verified passages are found.
- **Model Tiering (Cost & Latency Optimization)**
  - **Flagship Generator** (`gemini-3.8-flash`, `thinking_level=low`) synthesizes grounded answers with inline citations.
  - **Fast Utility Model** (`gemini-3.5-flash-lite`, `temperature=0.0`) handles query condensation, batched grading, and query rewriting.
- **Structure-Aware Ingestion**
  - Supports `.pdf`, `.md`, and UTF-8 `.txt` files (in-memory validation: size cap, `%PDF-` magic bytes, encrypted/scanned PDF rejection).
  - Splits Markdown on `#` / `##` / `###` headers and prepends contextual headers (`[Document: ... | Section: ... | Page: ...]`) to every chunk to boost both dense and sparse recall.
  - SHA-256 content fingerprinting skips unchanged re-uploads and prevents orphan chunks on update.
- **Built-in Lightweight Web UI & SSE Streaming**
  - Zero-dependency single-page UI served directly by FastAPI at `/` (no Node.js, no separate frontend server).
  - Streams live LangGraph stage transitions (`contextualize`, `retrieve`, `grade`, `rewrite`, `generate`, `fallback`), tokens, inline citation chips, scores, and execution traces via Server-Sent Events (`/query/stream`).
- **Security & Operational Hardening**
  - Optional constant-time `X-API-Key` auth (`hmac.compare_digest`), per-IP SlowAPI rate limiting, strict CORS allowlist, `LANGGRAPH_STRICT_MSGPACK=true`, XML boundary escaping against prompt injection, per-thread `asyncio.Lock` (LRU-bounded), and correlation IDs (`X-Request-ID`, `X-Process-Time-Ms`).

---

## Architecture

```mermaid
flowchart TD
    A["START"] --> B["contextualize (Fast LLM, skipped on Turn 1)"]
    B --> C["retrieve (ChromaDB Dense + BM25 Sparse + RRF)"]
    C --> D["grade (Batched JSON Schema Relevance Check)"]
    D -->|"relevant chunks found"| E["generate (Main LLM + Inline Citations)"]
    D -->|"0 relevant & retries left"| F["rewrite (Fast LLM Query Optimizer)"]
    F --> C
    D -->|"0 relevant & retries exhausted"| G["fallback (Safe Unverified Notice)"]
    E --> H["END"]
    G --> H
```

---

## Project Structure

```text
hybrid-crag-engine/
├── app/
│   ├── config.py          # Pydantic settings & startup invariant validation
│   ├── hybrid_store.py    # Asymmetric Gemini embeddings, ChromaDB, BM25Okapi & RRF
│   ├── ingestion.py       # File security validation, header-aware & contextual chunking
│   ├── main.py            # FastAPI server, SSE streaming, auth, locks & static UI route
│   ├── rag_graph.py       # LangGraph CRAG state machine, prompts & grounded generation
│   ├── schemas.py         # API request/response contracts & Gemini JSON schemas
│   └── static/
│       └── index.html     # Zero-dependency web UI (served at /)
├── sample_docs/
│   └── nova_engineering_handbook.md  # Sample handbook for testing & evals
├── eval_rag.py            # Automated LLM-as-a-Judge evaluation suite
├── requirements.txt       # Python dependencies
├── .env.example           # Environment configuration template
└── .gitignore
```

---

## Prerequisites

- **Python 3.11+** (tested on Python 3.13)
- A **Google AI Studio API Key** (`GEMINI_API_KEY`) from [aistudio.google.com](https://aistudio.google.com/)

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/hybrid-crag-engine.git
cd hybrid-crag-engine
```

### 2. Create a virtual environment & install dependencies

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_real_gemini_api_key
```

> **Never commit `.env` or `data/`** — both are already listed in `.gitignore`.

### 4. Start the server

```bash
uvicorn app.main:app --reload
```

### 5. Open the app

- **Web UI**: http://127.0.0.1:8000/
- **Interactive API Docs (Swagger)**: http://127.0.0.1:8000/docs
- **Health Check**: http://127.0.0.1:8000/health

On first launch, upload `sample_docs/nova_engineering_handbook.md` in the sidebar and try the built-in starter prompts.

---

## API Reference

| Method | Endpoint | Auth (`X-API-Key`) | Description |
|---|---|---|---|
| `GET` | `/` | No | Built-in lightweight Web UI |
| `GET` | `/health` | No | Index health, chunk counts (`dense` & `bm25`), active model names |
| `POST` | `/ingest` | Optional | Upload & index a `.pdf`, `.md`, or `.txt` file (`multipart/form-data`) |
| `DELETE` | `/documents/{doc_id}` | Optional | Remove a document from both ChromaDB and BM25 |
| `POST` | `/query` | Optional | Run CRAG workflow and return structured JSON response |
| `POST` | `/query/stream` | Optional | Stream live SSE events (`status`, `token`, `final`, `error`) |
| `GET` | `/sessions/{thread_id}` | Optional | Read persisted conversation history from SQLite |
| `DELETE` | `/sessions/{thread_id}` | Optional | Clear persisted conversation checkpoints for a session |

> `X-API-Key` is only enforced when `APP_API_KEY` is set in `.env`. Leave it blank for local testing.

### Example `curl` workflow

```bash
# 1. Ingest the sample document
curl -X POST http://127.0.0.1:8000/ingest \
  -F "file=@sample_docs/nova_engineering_handbook.md"

# 2. Query with multi-turn session memory
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What causes ERR_429_QUOTA_BURST and how do we fix it?",
    "thread_id": "demo_session_01"
  }'

# 3. Follow-up question using the same thread_id
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Does the learning stipend roll over?",
    "thread_id": "demo_session_01"
  }'
```

---

## Automated Evaluation

With the server running in one terminal, run the automated LLM-as-a-Judge evaluation suite in another:

```bash
source .venv/bin/activate
python eval_rag.py
```

`eval_rag.py` ingests `sample_docs/nova_engineering_handbook.md` and verifies:
1. Exact error-code lookup (`ERR_429_QUOTA_BURST`) — tests BM25 + Dense Hybrid Search.
2. Multi-turn setup & pronoun follow-up — tests SQLite checkpointing + query condensation.
3. Out-of-scope hallucination trap — tests CRAG grading, rewriting, and fallback.
4. Faithfulness & Answer Relevance scored 1–5 via Gemini structured output.

---

## Configuration Reference

All settings are validated at startup in `app/config.py` (see `.env.example` for full comments):

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Google AI Studio API key |
| `APP_API_KEY` | *(empty)* | Optional secret enforced via `X-API-Key` header |
| `LANGGRAPH_STRICT_MSGPACK` | `true` | Restricts SQLite checkpoint deserialization to safe built-in types |
| `LLM_MODEL` | `gemini-3.8-flash` | Primary generator model for grounded synthesis |
| `LLM_THINKING_LEVEL` | `low` | Reasoning depth (`low`, `medium`, `high`) |
| `FAST_LLM_MODEL` | `gemini-3.5-flash-lite` | Fast model for condensation, grading, and rewriting |
| `EMBEDDING_MODEL` | `gemini-embedding-2` | Embedding model (`gemini-embedding-2` or `gemini-embedding-001`) |
| `EMBEDDING_DIMENSIONS` | `768` | Matryoshka truncated vector size (`128`–`3072`) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Recursive chunking bounds (`overlap < size`) |
| `DENSE_TOP_K` / `SPARSE_TOP_K` | `8` / `8` | Pre-fusion candidates per retriever |
| `FINAL_TOP_K` | `5` | Post-RRF candidates passed to the grader |
| `RRF_K` | `60` | RRF smoothing constant |
| `DENSE_WEIGHT` / `SPARSE_WEIGHT` | `0.6` / `0.4` | Weighted RRF balance (`sum > 0`) |
| `MIN_DENSE_SIMILARITY` | `0.28` | Floor for cosine similarity (`0.0`–`1.0`) |
| `MAX_REWRITES` | `1` | Max CRAG query rewrite retries (`0`–`3`) |
| `MAX_HISTORY_TURNS` | `5` | Sliding window of saved user/assistant pairs |
| `MAX_CONTEXT_CHARS` | `14000` | Max packed context characters sent to the generator |
| `MAX_FILE_SIZE_MB` | `10` | Upload size limit |
| `DATA_DIR` | `./data` | Local storage for `chroma_db/` and `checkpoints.sqlite` |
| `CHROMA_COLLECTION_NAME` | `intermediate_rag_kb` | ChromaDB collection name |
| `ALLOWED_ORIGINS` | `["http://localhost:8000","http://127.0.0.1:8000"]` | CORS allowlist |
| `RATE_LIMIT_QUERY` / `RATE_LIMIT_INGEST` | `20/minute` / `10/minute` | SlowAPI per-IP rate limits |

> **Important:** Never mix vectors from different `EMBEDDING_MODEL` or `EMBEDDING_DIMENSIONS` settings inside the same ChromaDB collection. If you change either, delete `./data/chroma_db` and re-ingest your documents.

---

## Cleanup / Reset

To free disk space when not working on the project (equivalent to deleting `node_modules`):

```bash
rm -rf .venv
find . -type d -name "__pycache__" -exec rm -rf {} +
```

To wipe all indexed documents and chat history:

```bash
rm -rf data
```

---

## License

This project is licensed under the MIT License (add a `LICENSE` file when publishing on GitHub).
