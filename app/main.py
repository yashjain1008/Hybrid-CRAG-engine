"""
FastAPI Production Server with SSE Streaming, Multi-Turn Checkpointing & Security Hardening.

AI Engineering & Backend Patterns in This File:
1. Proper Async Resource Lifespan: Opens `AsyncSqliteSaver` inside an `async with` block
   in FastAPI's `lifespan` so the SQLite connection stays open during serving and shuts down
   cleanly on Ctrl+C without hanging the process.
2. Per-Thread Async Locking: Prevents race conditions when two concurrent HTTP requests
   hit the exact same conversation `thread_id` simultaneously.
3. Server-Sent Events (SSE) Streaming (`/query/stream`): Streams live LangGraph step statuses
   (`contextualize`, `retrieve`, `grade`, `rewrite`) plus real-time Gemini answer tokens to
   clients without needing WebSockets or Node.js.
4. Security Hardening:
   - `LANGGRAPH_STRICT_MSGPACK=true` prevents unsafe checkpoint deserialization.
   - Constant-time API key comparison (`hmac.compare_digest`).
   - Per-IP SlowAPI rate limiting + strict CORS allowlist + sanitized error handler.
"""

# asyncio: Thread offloading (`to_thread`) and per-session `asyncio.Lock` concurrency control.
import asyncio

# collections.OrderedDict: Bounded LRU registry for per-thread locks so memory never leaks.
from collections import OrderedDict

# contextlib.asynccontextmanager: Defines FastAPI startup/shutdown lifespan hooks cleanly.
from contextlib import asynccontextmanager

# hmac: Cryptographic constant-time comparison (`compare_digest`) preventing API-key timing attacks.
import hmac

# json: Serializes Server-Sent Events (SSE) event payloads safely to JSON strings.
import json

# logging: Structured timestamped server logs with request correlation IDs.
import logging

# os: Sets `LANGGRAPH_STRICT_MSGPACK=true` before LangGraph's SQLite checkpointer initializes.
import os

# pathlib.Path: Locates the bundled lightweight static frontend safely regardless of CWD.
from pathlib import Path

# time: High-precision monotonic timer (`perf_counter`) for accurate end-to-end latency metrics.
import time

# typing.AsyncIterator: Type annotation for async SSE stream generators.
from typing import AsyncIterator

# uuid: Generates unique request IDs (`X-Request-ID`) and default conversation `thread_id`s.
import uuid

# Enforce strict msgpack checkpoint deserialization before importing LangGraph's SQLite saver.
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

# fastapi: Core web framework primitives for routing, dependency injection, uploads, and headers.
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile, status

# fastapi.middleware.cors.CORSMiddleware: Restricts browser cross-origin access to trusted origins.
from fastapi.middleware.cors import CORSMiddleware

# fastapi.responses: JSON errors, StreamingResponse for SSE, and FileResponse for the bundled UI.
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

# langgraph.checkpoint.sqlite.aio.AsyncSqliteSaver: Async SQLite-backed LangGraph state persistence.
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

# slowapi: Per-client IP rate limiting middleware and HTTP 429 error handler.
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

# Local application modules
from app.config import Settings, get_settings
from app.hybrid_store import HybridStoreManager
from app.ingestion import (
    chunk_documents,
    compute_doc_id,
    compute_sha256,
    extract_documents,
    read_upload_bounded,
    sanitize_filename,
)
from app.rag_graph import build_rag_graph, extract_ai_text
from app.schemas import (
    ChatTurn,
    DeleteResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SessionHistoryResponse,
    SourceCitation,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

settings = get_settings()
limiter = Limiter(key_func=get_remote_address)

# Cap cached thread locks so an attacker sending millions of random thread_ids cannot leak RAM.
MAX_CACHED_THREAD_LOCKS = 2048


class BoundedLockRegistry:
    """LRU-bounded map of `thread_id -> asyncio.Lock` preventing concurrent writes to one thread."""

    def __init__(self, max_size: int = MAX_CACHED_THREAD_LOCKS) -> None:
        self._locks: OrderedDict[str, asyncio.Lock] = OrderedDict()
        self._max_size = max_size

    def get(self, key: str) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is not None:
            self._locks.move_to_end(key)
            return lock

        lock = asyncio.Lock()
        self._locks[key] = lock

        # Evict oldest unlocked entries when capacity is reached.
        while len(self._locks) > self._max_size:
            oldest_key, oldest_lock = next(iter(self._locks.items()))
            if oldest_lock.locked():
                break
            self._locks.pop(oldest_key, None)

        return lock


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup/shutdown manager:
    - Creates data directories.
    - Hydrates ChromaDB + BM25 Hybrid Store.
    - Opens persistent AsyncSqliteSaver checkpointer inside `async with` for clean shutdown.
    """
    logger.info("Starting Intermediate Corrective Hybrid RAG API...")
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    hybrid_store = HybridStoreManager(settings)
    await hybrid_store.initialize()

    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as checkpointer:
        rag_graph = build_rag_graph(
            hybrid_store=hybrid_store,
            settings=settings,
            checkpointer=checkpointer,
        )

        app.state.settings = settings
        app.state.hybrid_store = hybrid_store
        app.state.checkpointer = checkpointer
        app.state.rag_graph = rag_graph
        app.state.thread_locks = BoundedLockRegistry()

        logger.info("Server ready | checkpoint_db=%s", settings.checkpoint_db_path)
        yield

    logger.info("Shutdown complete.")


app = FastAPI(
    title="Intermediate Production RAG API (Hybrid Search + CRAG + Memory)",
    version="2.0.0",
    description=(
        "Corrective Hybrid Conversational RAG built with FastAPI, LangChain, LangGraph, "
        "ChromaDB, BM25, SQLite Checkpointing, and Google Gemini."
    ),
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    """Attaches a short correlation ID and server latency header to every HTTP response."""
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    start = time.perf_counter()

    response = await call_next(request)

    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Logs full tracebacks internally while returning sanitized 500 JSON to external clients."""
    request_id = getattr(request.state, "request_id", "unknown")
    logger.exception("Unhandled error | request_id=%s | path=%s", request_id, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "An internal error occurred while processing your request.",
            "request_id": request_id,
        },
    )


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    app_settings: Settings = Depends(get_settings),
) -> None:
    """Constant-time API key check (active only when `APP_API_KEY` is configured in `.env`)."""
    if app_settings.app_api_key is None:
        return

    expected = app_settings.app_api_key.get_secret_value()
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


def _build_turn_input(payload: QueryRequest) -> dict:
    """
    Constructs the per-turn LangGraph input payload.
    CRITICAL: Explicitly resets per-turn state keys so previous turn values stored in the
    SQLite checkpointer never leak into the new turn (while preserving `chat_history`).
    """
    return {
        "question": payload.question,
        "doc_id_filter": payload.doc_id,
        "top_k": payload.top_k or settings.final_top_k,
        "standalone_query": "",
        "search_query": "",
        "rewrite_count": 0,
        "candidate_chunks": [],
        "graded_chunks": [],
        "context_text": "",
        "trace": [],
        "answer": "",
        "grounded": False,
    }


def _build_citations(graded_chunks: list[dict]) -> list[SourceCitation]:
    """Converts internal graded chunk dicts into lightweight API citation objects."""
    return [
        SourceCitation(
            doc_id=c["doc_id"],
            source=c["source"],
            section=c.get("section"),
            page=c.get("page"),
            chunk_index=c["chunk_index"],
            rrf_score=c["rrf_score"],
            dense_similarity=c.get("dense_similarity"),
            bm25_score=c.get("bm25_score"),
            retrieval_sources=c.get("retrieval_sources", []),
            snippet=(c["content"][:260] + "...") if len(c["content"]) > 260 else c["content"],
        )
        for c in graded_chunks
    ]


def _format_sse(event: str, data: dict) -> str:
    """Formats a single Server-Sent Event frame compliant with the W3C EventSource spec."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# =============================================================================
# Endpoints
# =============================================================================

FRONTEND_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Serves the lightweight zero-dependency web UI at the root URL."""
    if not FRONTEND_INDEX_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Frontend UI file not found.",
        )
    return FileResponse(
        FRONTEND_INDEX_PATH,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health_check(request: Request) -> HealthResponse:
    """Verifies that both ChromaDB and BM25 indexes are healthy and synchronized."""
    store: HybridStoreManager = request.app.state.hybrid_store
    total_chunks = await store.count_chunks()
    return HealthResponse(
        status="ok",
        collection_name=settings.chroma_collection_name,
        total_chunks=total_chunks,
        bm25_indexed_chunks=store.bm25_chunk_count,
        llm_model=settings.llm_model,
        fast_llm_model=settings.fast_llm_model,
        embedding_model=settings.embedding_model,
    )


@app.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
    tags=["Knowledge Base"],
)
@limiter.limit(settings.rate_limit_ingest)
async def ingest_document(
    request: Request,
    file: UploadFile = File(..., description="PDF, Markdown (.md), or UTF-8 Text (.txt) file."),
) -> IngestResponse:
    """Validates, parses, context-chunks, and indexes a document into ChromaDB + BM25."""
    safe_name, extension = sanitize_filename(file.filename)
    file_bytes = await read_upload_bounded(file, settings.max_file_size_bytes)

    doc_id = compute_doc_id(safe_name)
    content_sha256 = compute_sha256(file_bytes)

    raw_docs = await asyncio.to_thread(extract_documents, file_bytes, safe_name, extension)
    total_chars = sum(len(d.page_content) for d in raw_docs)

    chunks = await asyncio.to_thread(
        chunk_documents,
        raw_docs,
        doc_id,
        content_sha256,
        settings.chunk_size,
        settings.chunk_overlap,
    )

    store: HybridStoreManager = request.app.state.hybrid_store
    ingest_status, chunk_count = await store.upsert_document(
        doc_id=doc_id,
        content_sha256=content_sha256,
        chunks=chunks,
    )

    return IngestResponse(
        status=ingest_status,
        doc_id=doc_id,
        filename=safe_name,
        chunks_created=chunk_count,
        characters_extracted=total_chars,
        content_sha256=content_sha256,
    )


@app.delete(
    "/documents/{doc_id}",
    response_model=DeleteResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["Knowledge Base"],
)
async def delete_document(request: Request, doc_id: str) -> DeleteResponse:
    """Deletes a document from both ChromaDB and the synchronized BM25 index."""
    store: HybridStoreManager = request.app.state.hybrid_store
    removed = await store.delete_document(doc_id)
    if removed == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No indexed chunks found for doc_id '{doc_id}'.",
        )
    return DeleteResponse(deleted=True, doc_id=doc_id, chunks_removed=removed)


@app.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["RAG"],
)
@limiter.limit(settings.rate_limit_query)
async def query_rag(request: Request, payload: QueryRequest) -> QueryResponse:
    """Executes the full Corrective Hybrid RAG LangGraph workflow and returns structured JSON."""
    start = time.perf_counter()
    thread_id = payload.thread_id or f"sess_{uuid.uuid4().hex[:12]}"
    thread_lock = request.app.state.thread_locks.get(thread_id)
    rag_graph = request.app.state.rag_graph

    async with thread_lock:
        final_state = await rag_graph.ainvoke(
            _build_turn_input(payload),
            config={"configurable": {"thread_id": thread_id}},
        )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    citations = _build_citations(final_state.get("graded_chunks") or [])

    return QueryResponse(
        thread_id=thread_id,
        answer=final_state["answer"],
        grounded=final_state["grounded"],
        standalone_query=final_state.get("standalone_query", payload.question),
        final_search_query=final_state.get("search_query", payload.question),
        rewrite_attempts=final_state.get("rewrite_count", 0),
        citations=citations,
        trace=final_state.get("trace") or [],
        latency_ms=latency_ms,
        model=settings.llm_model,
    )


@app.post(
    "/query/stream",
    dependencies=[Depends(verify_api_key)],
    tags=["RAG"],
)
@limiter.limit(settings.rate_limit_query)
async def query_rag_stream(request: Request, payload: QueryRequest) -> StreamingResponse:
    """
    Streams Server-Sent Events (SSE) in real time:
    - `event: status` -> live progress as LangGraph runs contextualize/retrieve/grade/rewrite
    - `event: token`  -> live Gemini answer tokens as they generate (only from `generate` node!)
    - `event: final`  -> final citations, trace, thread_id, and total latency
    """
    thread_id = payload.thread_id or f"sess_{uuid.uuid4().hex[:12]}"
    thread_lock = request.app.state.thread_locks.get(thread_id)
    rag_graph = request.app.state.rag_graph
    request_id = getattr(request.state, "request_id", "unknown")

    async def event_generator() -> AsyncIterator[str]:
        start = time.perf_counter()
        final_snapshot: dict = {
            "standalone_query": payload.question,
            "search_query": payload.question,
            "rewrite_count": 0,
            "graded_chunks": [],
            "trace": [],
            "answer": "",
            "grounded": False,
        }

        try:
            async with thread_lock:
                yield _format_sse("status", {"stage": "started", "thread_id": thread_id})

                # `stream_mode=["updates", "messages"]` streams BOTH node transitions AND tokens.
                async for mode, chunk in rag_graph.astream(
                    _build_turn_input(payload),
                    config={"configurable": {"thread_id": thread_id}},
                    stream_mode=["updates", "messages"],
                ):
                    if mode == "messages":
                        msg_chunk, metadata = chunk
                        # Emit live tokens ONLY from the user-facing `generate` node (never internal JSON!).
                        if metadata.get("langgraph_node") == "generate":
                            delta = extract_ai_text(msg_chunk)
                            if delta:
                                yield _format_sse("token", {"text": delta})

                    elif mode == "updates":
                        for node_name, node_update in chunk.items():
                            if isinstance(node_update, dict):
                                final_snapshot.update(node_update)
                            yield _format_sse(
                                "status",
                                {
                                    "stage": node_name,
                                    "rewrite_count": final_snapshot.get("rewrite_count", 0),
                                    "relevant_chunks": len(final_snapshot.get("graded_chunks") or []),
                                },
                            )

                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                citations = [
                    c.model_dump()
                    for c in _build_citations(final_snapshot.get("graded_chunks") or [])
                ]
                yield _format_sse(
                    "final",
                    {
                        "thread_id": thread_id,
                        "answer": final_snapshot["answer"],
                        "grounded": final_snapshot["grounded"],
                        "standalone_query": final_snapshot["standalone_query"],
                        "final_search_query": final_snapshot["search_query"],
                        "rewrite_attempts": final_snapshot["rewrite_count"],
                        "citations": citations,
                        "trace": final_snapshot["trace"],
                        "latency_ms": latency_ms,
                        "model": settings.llm_model,
                    },
                )
        except Exception:
            logger.exception("Streaming error | request_id=%s | thread_id=%s", request_id, thread_id)
            yield _format_sse(
                "error",
                {
                    "detail": "Stream interrupted due to an internal server error.",
                    "request_id": request_id,
                },
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Prevents Nginx/reverse proxies from buffering SSE chunks.
            "X-Accel-Buffering": "no",
        },
    )


@app.get(
    "/sessions/{thread_id}",
    response_model=SessionHistoryResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["Sessions"],
)
async def get_session_history(request: Request, thread_id: str) -> SessionHistoryResponse:
    """Inspects persisted multi-turn conversation history stored in SQLite for `thread_id`."""
    rag_graph = request.app.state.rag_graph
    snapshot = await rag_graph.aget_state(config={"configurable": {"thread_id": thread_id}})
    values = snapshot.values if snapshot and snapshot.values else {}
    raw_history = values.get("chat_history") or []
    messages = [ChatTurn(role=m["role"], content=m["content"]) for m in raw_history]
    return SessionHistoryResponse(
        thread_id=thread_id,
        message_count=len(messages),
        messages=messages,
    )


@app.delete(
    "/sessions/{thread_id}",
    dependencies=[Depends(verify_api_key)],
    tags=["Sessions"],
)
async def clear_session_history(request: Request, thread_id: str) -> dict:
    """Deletes all persisted checkpoints for `thread_id` (useful for privacy / fresh chats)."""
    checkpointer: AsyncSqliteSaver = request.app.state.checkpointer
    await checkpointer.adelete_thread(thread_id)
    return {"cleared": True, "thread_id": thread_id}