"""
API Data Contracts & Gemini Structured Output Schemas.

AI Engineering Concepts in This File:
1. Defensive Input Validation: Every user input (`question`, `thread_id`, `doc_id`) is
   validated and stripped of hidden control characters before hitting our database or LLM.
2. Structured Outputs (Constrained Decoding): Instead of asking an LLM to "reply YES or NO"
   and praying regex parsing works, we pass Pydantic models (`BatchGradeOutput`,
   `RewrittenQueryOutput`) to Gemini's native `json_schema` mode. Gemini constrains token
   sampling so the output ALWAYS conforms to our exact JSON contract.
3. Observability Trace: Exposing `standalone_query`, `final_search_query`, `rewrite_attempts`,
   and `trace` lets developers inspect *why* the RAG pipeline behaved the way it did.
"""

# re: Standard library regular expression engine used to strip ASCII control characters.
import re

# typing.Literal: Restricts string fields to a fixed closed set of allowed statuses.
from typing import Literal

# pydantic.BaseModel: Base class for JSON validation, serialization, and LLM schema generation.
# pydantic.Field: Attaches constraints, defaults, and descriptions (Gemini reads these descriptions!).
# pydantic.field_validator: Runs custom sanitization on specific input fields.
from pydantic import BaseModel, Field, field_validator


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


# =============================================================================
# 1. Public FastAPI Request & Response Schemas
# =============================================================================

class QueryRequest(BaseModel):
    """Payload accepted by POST /query and POST /query/stream."""

    question: str = Field(
        ...,
        min_length=2,
        max_length=1500,
        description="User's question (may be a follow-up referencing earlier turns in thread_id).",
        examples=["Does the annual learning stipend roll over to next year?"],
    )
    thread_id: str | None = Field(
        default=None,
        min_length=4,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$",
        description=(
            "Conversation session ID for multi-turn memory. "
            "If omitted, a new thread_id is generated and returned."
        ),
        examples=["session_demo_01"],
    )
    doc_id: str | None = Field(
        default=None,
        min_length=8,
        max_length=64,
        pattern=r"^[a-fA-F0-9_-]+$",
        description="Optional metadata filter restricting Hybrid Search to one document.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description="Optional override for how many fused chunks enter the CRAG grader.",
    )

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
        if len(cleaned) < 2:
            raise ValueError("Question must contain at least 2 visible characters.")
        return cleaned


class SourceCitation(BaseModel):
    """Rich provenance object showing both Dense and Sparse retrieval signals for a cited chunk."""

    doc_id: str
    source: str
    section: str | None = None
    page: int | None = None
    chunk_index: int
    rrf_score: float = Field(ge=0.0, description="Combined Reciprocal Rank Fusion score.")
    dense_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    bm25_score: float | None = Field(default=None, ge=0.0)
    retrieval_sources: list[str] = Field(
        description="Which retrievers surfaced this chunk: ['dense'], ['bm25'], or ['dense', 'bm25']."
    )
    snippet: str


class QueryResponse(BaseModel):
    """Full transparent RAG response returned by POST /query."""

    thread_id: str
    answer: str
    grounded: bool
    standalone_query: str = Field(
        description="Follow-up question resolved into a self-contained query using chat history."
    )
    final_search_query: str = Field(
        description="Actual query that produced the final chunks (differs if CRAG rewrite ran)."
    )
    rewrite_attempts: int = Field(ge=0)
    citations: list[SourceCitation]
    trace: list[str] = Field(description="Step-by-step execution path taken through LangGraph.")
    latency_ms: float
    model: str


class IngestResponse(BaseModel):
    """Response returned by POST /ingest."""

    status: Literal["ingested", "unchanged"]
    doc_id: str
    filename: str
    chunks_created: int
    characters_extracted: int
    content_sha256: str


class DeleteResponse(BaseModel):
    """Response returned by DELETE /documents/{doc_id}."""

    deleted: bool
    doc_id: str
    chunks_removed: int


class ChatTurn(BaseModel):
    """Single persisted message stored in a conversation thread."""

    role: Literal["user", "assistant"]
    content: str


class SessionHistoryResponse(BaseModel):
    """Response returned by GET /sessions/{thread_id}."""

    thread_id: str
    message_count: int
    messages: list[ChatTurn]


class HealthResponse(BaseModel):
    """Operational readiness & runtime telemetry returned by GET /health."""

    status: Literal["ok"]
    collection_name: str
    total_chunks: int
    bm25_indexed_chunks: int
    llm_model: str
    fast_llm_model: str
    embedding_model: str


# =============================================================================
# 2. Internal Gemini Structured Output Schemas (Used Inside LangGraph Nodes)
# =============================================================================

class StandaloneQueryOutput(BaseModel):
    """Schema for converting a conversational follow-up into a self-contained search query."""

    standalone_query: str = Field(
        ...,
        description=(
            "A self-contained version of the user's latest question that resolves pronouns "
            "using chat history, without answering the question."
        ),
    )


class ChunkGrade(BaseModel):
    """Binary relevance verdict for a single retrieved candidate chunk."""

    chunk_id: int = Field(..., ge=0, description="Zero-based index of the candidate chunk.")
    relevant: bool = Field(
        ...,
        description=(
            "True if the chunk contains facts, definitions, policies, or error details useful "
            "for answering the query; False if off-topic or unhelpful."
        ),
    )
    reason: str = Field(..., max_length=200, description="Very brief 1-sentence justification.")


class BatchGradeOutput(BaseModel):
    """Batched relevance grades for all retrieved chunks in a single fast LLM call."""

    grades: list[ChunkGrade] = Field(
        ...,
        description="One grade object for every candidate chunk ID provided in the prompt.",
    )


class RewrittenQueryOutput(BaseModel):
    """Schema for Corrective RAG self-healing query reformulation."""

    rewritten_query: str = Field(
        ...,
        description=(
            "An improved search query using broader terminology, synonyms, or stripped filler "
            "words to improve both keyword (BM25) and semantic (vector) recall."
        ),
    )
    rationale: str = Field(..., max_length=200, description="Why this rewrite should improve recall.")