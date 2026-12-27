"""
Centralized Application Configuration & Validation.

AI Engineering Concepts in This File:
1. Model Tiering (LLM Routing): Real production AI systems do NOT use an expensive flagship
   model for every internal step. We pair a fast/cheap utility tier (`gemini-3.5-flash-lite`)
   for query rewriting and relevance grading with a stronger synthesis tier (`gemini-3.8-flash`)
   for the final user-facing answer.
2. Fail-Fast Configuration: Validating mathematical invariants (e.g., `chunk_overlap < chunk_size`,
   positive RRF weights) at server startup catches broken configs before a single user hits `/query`.
3. Secret Hygiene: `SecretStr` prevents accidental leakage of `GEMINI_API_KEY` into logs/tracebacks.
"""

# functools.lru_cache: Caches `get_settings()` in memory so `.env` is parsed once, not per request.
from functools import lru_cache

# pathlib.Path: Cross-platform filesystem path abstraction (handles macOS paths cleanly).
from pathlib import Path

# typing.Literal: Restricts configuration fields to an explicit set of valid constant strings.
from typing import Literal

# pydantic.Field: Declares validation bounds (ge, le), defaults, and OpenAPI descriptions.
# pydantic.SecretStr: Wraps credentials so `repr()`/`str()` prints `**********` instead of raw secrets.
# pydantic.model_validator: Validates relationships across multiple config fields together.
from pydantic import Field, SecretStr, model_validator

# pydantic_settings.BaseSettings: Reads environment variables and `.env` files into typed Python objects.
# pydantic_settings.SettingsConfigDict: Configures `.env` path, encoding, and unknown-var behavior.
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly typed runtime configuration for the Intermediate RAG API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Credentials ---
    gemini_api_key: SecretStr = Field(..., description="Google AI Studio API key.")
    app_api_key: SecretStr | None = Field(
        default=None,
        description="Optional client API key enforced via the X-API-Key header.",
    )

    # --- Model Tiering ---
    llm_model: str = Field(
        default="gemini-3.8-flash",
        description="Primary Gemini model for grounded synthesis and citation generation.",
    )
    # Concept — Thinking Level:
    # Gemini 3+ reasoning models let you trade latency for deeper reasoning.
    # On gemini-3.8-flash, valid values are "low", "medium", and "high" ("minimal" errors).
    # Using "low" keeps real-time RAG fast while maintaining strong grounded reasoning.
    llm_thinking_level: Literal["low", "medium", "high"] | None = Field(default="low")

    fast_llm_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Fast, cost-efficient model for query condensation, chunk grading, and rewriting.",
    )

    embedding_model: str = Field(
        default="gemini-embedding-2",
        description="Gemini embedding model mapping text into dense semantic vectors.",
    )
    # Concept — Matryoshka Representation Learning (MRL):
    # Truncating 3072-dim vectors to 768 dims cuts memory & disk footprint by 4x with tiny quality loss.
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)

    # --- LLM Generation Hyperparameters ---
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_timeout_seconds: int = Field(default=35, ge=5, le=120)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # --- Chunking & Hybrid Retrieval (Dense + BM25 + RRF) ---
    chunk_size: int = Field(default=800, ge=150, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)

    # How many candidates each retriever fetches BEFORE Reciprocal Rank Fusion merges them.
    dense_top_k: int = Field(default=8, ge=1, le=25)
    sparse_top_k: int = Field(default=8, ge=1, le=25)
    # Final number of fused candidates sent to the Corrective RAG document grader.
    final_top_k: int = Field(default=5, ge=1, le=15)

    # Concept — RRF Smoothing Constant (k=60):
    # In Reciprocal Rank Fusion: score = weight / (rrf_k + rank).
    # Standard literature value k=60 prevents rank #1 from completely dominating consensus items.
    rrf_k: int = Field(default=60, ge=1, le=200)
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    sparse_weight: float = Field(default=0.4, ge=0.0, le=1.0)

    # Floor for dense-only candidates so totally unrelated vectors don't flood the grader.
    min_dense_similarity: float = Field(default=0.28, ge=0.0, le=1.0)

    # --- Corrective RAG (CRAG) & Conversational Memory Bounds ---
    # Hard cap on query rewrites prevents infinite agent loops and surprise LLM bills.
    max_rewrites: int = Field(default=1, ge=0, le=3)
    # Sliding window of past user/assistant turns kept per thread_id.
    max_history_turns: int = Field(default=5, ge=1, le=20)
    # Character budget for packed context sent to the generator LLM.
    max_context_chars: int = Field(default=14000, ge=1000, le=100000)

    # --- Storage, Security & Rate Limits ---
    max_file_size_mb: int = Field(default=10, ge=1, le=50)
    data_dir: Path = Field(default=Path("./data"))
    chroma_collection_name: str = Field(default="intermediate_rag_kb", min_length=3, max_length=63)
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8000", "http://127.0.0.1:8000"]
    )
    rate_limit_query: str = Field(default="20/minute")
    rate_limit_ingest: str = Field(default="10/minute")

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def chroma_persist_dir(self) -> Path:
        return self.data_dir / "chroma_db"

    @property
    def checkpoint_db_path(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    @model_validator(mode="after")
    def validate_invariants(self) -> "Settings":
        """Enforces cross-field invariants that single-field bounds cannot express."""
        raw_key = self.gemini_api_key.get_secret_value().strip()
        if not raw_key or raw_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is missing or still uses the placeholder value in .env."
            )

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be less than CHUNK_SIZE ({self.chunk_size})."
            )

        if (self.dense_weight + self.sparse_weight) <= 0.0:
            raise ValueError("DENSE_WEIGHT + SPARSE_WEIGHT must be greater than 0.")

        if self.app_api_key is not None and not self.app_api_key.get_secret_value().strip():
            self.app_api_key = None

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton accessor returning validated settings."""
    return Settings()