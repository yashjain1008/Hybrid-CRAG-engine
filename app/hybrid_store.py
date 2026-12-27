"""
Hybrid Retrieval Engine: Dense Vector Search (ChromaDB) + Sparse Lexical Search (BM25) + RRF.

AI Engineering Concepts in This File:
1. Why Hybrid Search Beats Pure Vector Search:
   - Dense Embeddings excel at *semantic meaning* ("remote work rules" <-> "telecommuting policy")
     but often miss exact error codes (`ERR_429_QUOTA`), ticket IDs (`SEV-1`), or acronyms.
   - Sparse BM25 excels at *exact term frequency & rarity* (TF-IDF with length normalization)
     but fails when users paraphrase with synonyms.
   - Running BOTH in parallel and fusing them gives the best of both worlds.
2. Reciprocal Rank Fusion (RRF):
   Because cosine similarity (0..1) and BM25 scores (0..infinity) live on incompatible scales,
   adding raw scores directly breaks ranking. RRF instead merges *rank positions*:
       RRF_score(doc) = (w_dense / (k + rank_dense)) + (w_sparse / (k + rank_sparse))
   Documents appearing high in BOTH retrievers naturally rise to the very top.
3. Gemini Embedding 2 vs. Embedding 001 Nuance:
   Per Google's official docs, `gemini-embedding-2` does NOT accept the `task_type` API param;
   asymmetric retrieval uses prompt prefixes (`task: question answering | query: ...` and
   `title: none | text: ...`), and truncated 768-dim vectors are auto-normalized.
   `gemini-embedding-001` uses explicit `task_type` parameters. This wrapper supports BOTH.
4. Single Source of Truth Synchronization:
   ChromaDB persists on disk; the in-memory BM25 index is hydrated from ChromaDB at startup
   and atomically rebuilt under an `asyncio.Lock` whenever documents are ingested or deleted.
"""

# asyncio: Provides async locks (`asyncio.Lock`), parallel execution (`asyncio.gather`),
# and thread offloading (`asyncio.to_thread`) for CPU/SQLite operations.
import asyncio

# dataclasses.dataclass: Lightweight container for storing BM25 chunk records cleanly in RAM.
from dataclasses import dataclass

# logging: Structured server logging for retrieval diagnostics and index synchronization.
import logging

# re: Regular expressions for custom BM25 tokenization (preserves codes like `sev-1`, `err_504`).
import re

# typing.Any: Type hint for dynamic ChromaDB metadata/dictionary structures.
from typing import Any

# langchain_chroma.Chroma: Persistent local vector database wrapper with HNSW cosine indexing.
from langchain_chroma import Chroma

# langchain_core.documents.Document: Standard LangChain text + metadata representation.
from langchain_core.documents import Document

# langchain_core.embeddings.Embeddings: Base abstract class required by LangChain vector stores.
from langchain_core.embeddings import Embeddings

# langchain_google_genai.GoogleGenerativeAIEmbeddings: Official Gemini embedding API client.
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# rank_bm25.BM25Okapi: Classic Okapi BM25 ranking algorithm for fast sparse keyword search.
from rank_bm25 import BM25Okapi

# app.config.Settings: Validated runtime configuration object.
from app.config import Settings

logger = logging.getLogger(__name__)

# Batch size for embedding + ChromaDB writes (respects API and SQLite limits).
UPSERT_BATCH_SIZE = 50

# Keeps alphanumeric words, underscores, hyphens, and dotted version numbers (e.g. "sev-1", "err_429", "v3.8").
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

# Lightweight English stopword set so BM25 focuses on informative keywords rather than filler.
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
        "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it",
        "its", "me", "my", "no", "not", "of", "on", "or", "our", "so", "that", "the",
        "their", "them", "there", "these", "they", "this", "to", "us", "was", "we",
        "were", "what", "when", "where", "which", "who", "why", "will", "with", "you", "your",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """
    Deterministic lexical tokenizer applied identically to indexed chunks and search queries.
    Edge Case: If a query consists entirely of stopwords (e.g., "what is it"), falls back
    to keeping all raw tokens so BM25 never receives an empty list unnecessarily.
    """
    raw_tokens = _TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in raw_tokens if tok not in _STOPWORDS and len(tok) > 1]
    return filtered if filtered else raw_tokens


class AsymmetricGeminiEmbeddings(Embeddings):
    """
    Production embedding adapter that applies the exact asymmetric strategy required by
    whichever Gemini embedding model is configured in `.env`.
    """

    def __init__(self, settings: Settings) -> None:
        self._model = settings.embedding_model
        self._is_embedding_2 = "gemini-embedding-2" in self._model.lower()
        api_key = settings.gemini_api_key.get_secret_value()

        if self._is_embedding_2:
            # gemini-embedding-2 uses prompt prefixes instead of `task_type` and auto-normalizes
            # truncated Matryoshka dimensions (e.g., 768).
            self._shared_embedder = GoogleGenerativeAIEmbeddings(
                model=self._model,
                google_api_key=api_key,
                output_dimensionality=settings.embedding_dimensions,
            )
            self._doc_embedder = self._shared_embedder
            self._query_embedder = self._shared_embedder
        else:
            # gemini-embedding-001 supports explicit `task_type` API parameters.
            self._doc_embedder = GoogleGenerativeAIEmbeddings(
                model=self._model,
                google_api_key=api_key,
                output_dimensionality=settings.embedding_dimensions,
                task_type="RETRIEVAL_DOCUMENT",
            )
            self._query_embedder = GoogleGenerativeAIEmbeddings(
                model=self._model,
                google_api_key=api_key,
                output_dimensionality=settings.embedding_dimensions,
                task_type="RETRIEVAL_QUERY",
            )

    def _format_doc(self, text: str) -> str:
        return f"title: none | text: {text}" if self._is_embedding_2 else text

    def _format_query(self, text: str) -> str:
        return f"task: question answering | query: {text}" if self._is_embedding_2 else text

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        formatted = [self._format_doc(t) for t in texts]
        return self._doc_embedder.embed_documents(formatted)

    def embed_query(self, text: str) -> list[float]:
        return self._query_embedder.embed_query(self._format_query(text))

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        formatted = [self._format_doc(t) for t in texts]
        return await self._doc_embedder.aembed_documents(formatted)

    async def aembed_query(self, text: str) -> list[float]:
        return await self._query_embedder.aembed_query(self._format_query(text))


@dataclass(slots=True)
class _BM25Record:
    """Compact in-memory mirror of a persisted ChromaDB chunk for fast BM25 scoring."""

    chunk_uid: str
    doc_id: str
    content: str
    metadata: dict[str, Any]
    tokens: list[str]


class HybridStoreManager:
    """
    Unified async facade managing both persistent ChromaDB (dense) and synchronized
    in-memory BM25Okapi (sparse) indexes with Reciprocal Rank Fusion.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._write_lock = asyncio.Lock()

        settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self._embeddings = AsymmetricGeminiEmbeddings(settings)
        self._chroma = Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=self._embeddings,
            persist_directory=str(settings.chroma_persist_dir),
            # Cosine distance measures semantic angle cleanly across truncated MRL vectors.
            collection_metadata={"hnsw:space": "cosine"},
        )

        # In-memory sparse index state (populated via `await initialize()`).
        self._bm25_records: list[_BM25Record] = []
        self._bm25_index: BM25Okapi | None = None

    async def initialize(self) -> None:
        """Hydrates the BM25 sparse index from persisted ChromaDB records on server startup."""
        async with self._write_lock:
            await asyncio.to_thread(self._rebuild_bm25_sync)
        logger.info(
            "HybridStore ready | collection=%s | chunks=%d | model=%s",
            self._settings.chroma_collection_name,
            len(self._bm25_records),
            self._settings.embedding_model,
        )

    def _rebuild_bm25_sync(self) -> None:
        """
        Rebuilds the in-memory BM25Okapi index from ChromaDB (single source of truth).
        Because BM25 operates purely on tokenized text in RAM, rebuilding takes only a few
        milliseconds for thousands of chunks and guarantees zero drift between dense & sparse stores.
        """
        snapshot: dict[str, Any] = self._chroma._collection.get(
            include=["documents", "metadatas"]
        )
        ids: list[str] = snapshot.get("ids") or []
        docs: list[str] = snapshot.get("documents") or []
        metas: list[dict[str, Any]] = snapshot.get("metadatas") or []

        records: list[_BM25Record] = []
        corpus_tokens: list[list[str]] = []

        for chunk_id, text, meta in zip(ids, docs, metas):
            if not text:
                continue
            safe_meta = dict(meta or {})
            uid = str(safe_meta.get("chunk_uid") or chunk_id)
            doc_id = str(safe_meta.get("doc_id") or "unknown")
            tokens = tokenize_for_bm25(text)
            if not tokens:
                continue
            records.append(
                _BM25Record(
                    chunk_uid=uid,
                    doc_id=doc_id,
                    content=text,
                    metadata=safe_meta,
                    tokens=tokens,
                )
            )
            corpus_tokens.append(tokens)

        self._bm25_records = records
        self._bm25_index = BM25Okapi(corpus_tokens) if corpus_tokens else None

    async def count_chunks(self) -> int:
        return await asyncio.to_thread(self._chroma._collection.count)

    @property
    def bm25_chunk_count(self) -> int:
        return len(self._bm25_records)

    async def upsert_document(
        self,
        doc_id: str,
        content_sha256: str,
        chunks: list[Document],
    ) -> tuple[str, int]:
        """Idempotently upserts chunks into ChromaDB and atomically refreshes BM25."""
        async with self._write_lock:
            existing = await asyncio.to_thread(
                self._chroma._collection.get,
                where={"doc_id": doc_id},
                include=["metadatas"],
            )
            existing_ids: list[str] = existing.get("ids") or []
            existing_metas: list[dict[str, Any]] = existing.get("metadatas") or []

            if existing_ids and existing_metas:
                if existing_metas[0].get("content_sha256") == content_sha256:
                    logger.info("Skipping unchanged document | doc_id=%s", doc_id)
                    return "unchanged", len(existing_ids)

                # Purge stale chunks before indexing updated version to prevent orphan chunks.
                await asyncio.to_thread(self._chroma._collection.delete, ids=existing_ids)

            for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
                batch_docs = chunks[start : start + UPSERT_BATCH_SIZE]
                batch_ids = [str(doc.metadata["chunk_uid"]) for doc in batch_docs]
                await self._chroma.aadd_documents(documents=batch_docs, ids=batch_ids)

            await asyncio.to_thread(self._rebuild_bm25_sync)
            logger.info("Indexed document | doc_id=%s | chunks=%d", doc_id, len(chunks))
            return "ingested", len(chunks)

    async def delete_document(self, doc_id: str) -> int:
        """Removes all chunks for `doc_id` from both ChromaDB and BM25."""
        async with self._write_lock:
            existing = await asyncio.to_thread(
                self._chroma._collection.get,
                where={"doc_id": doc_id},
                include=[],
            )
            ids_to_delete: list[str] = existing.get("ids") or []
            if not ids_to_delete:
                return 0

            await asyncio.to_thread(self._chroma._collection.delete, ids=ids_to_delete)
            await asyncio.to_thread(self._rebuild_bm25_sync)
            logger.info("Deleted document | doc_id=%s | removed=%d", doc_id, len(ids_to_delete))
            return len(ids_to_delete)

    async def _dense_search(
        self,
        query: str,
        k: int,
        doc_id_filter: str | None,
    ) -> list[tuple[Document, float]]:
        """Runs semantic HNSW cosine search on ChromaDB with empty-index and k-clamping guards."""
        total = await self.count_chunks()
        if total == 0:
            return []

        effective_k = min(k, total)
        chroma_filter = {"doc_id": doc_id_filter} if doc_id_filter else None

        if chroma_filter is not None:
            doc_records = await asyncio.to_thread(
                self._chroma._collection.get,
                where=chroma_filter,
                include=[],
            )
            doc_count = len(doc_records.get("ids") or [])
            if doc_count == 0:
                return []
            effective_k = min(effective_k, doc_count)

        raw_hits = await self._chroma.asimilarity_search_with_score(
            query=query,
            k=effective_k,
            filter=chroma_filter,
        )

        results: list[tuple[Document, float]] = []
        for doc, cosine_distance in raw_hits:
            # Convert Chroma cosine distance [0..2] -> intuitive cosine similarity [0..1].
            similarity = max(0.0, min(1.0, 1.0 - float(cosine_distance)))
            if similarity >= self._settings.min_dense_similarity:
                results.append((doc, round(similarity, 4)))

        results.sort(key=lambda item: item[1], reverse=True)
        return results

    def _sparse_bm25_search_sync(
        self,
        query: str,
        k: int,
        doc_id_filter: str | None,
    ) -> list[tuple[_BM25Record, float]]:
        """
        Scores indexed chunks via Okapi BM25.
        CRITICAL BUG GUARD: Strictly discards records with score <= 0.0 so chunks with zero
        keyword overlap never receive artificial top ranks during RRF fusion.
        """
        # Grab local immutable references to stay safe if a concurrent write swaps the index.
        records = self._bm25_records
        bm25 = self._bm25_index
        if not records or bm25 is None:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        scores = bm25.get_scores(query_tokens)
        scored: list[tuple[_BM25Record, float]] = []
        for record, raw_score in zip(records, scores):
            score_val = float(raw_score)
            if score_val <= 0.0:
                continue
            if doc_id_filter and record.doc_id != doc_id_filter:
                continue
            scored.append((record, round(score_val, 4)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]

    async def hybrid_search(
        self,
        query: str,
        final_k: int | None = None,
        doc_id_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Executes Dense Vector Search and Sparse BM25 Search in parallel, then merges both
        ranked lists via weighted Reciprocal Rank Fusion (RRF).
        """
        dense_k = self._settings.dense_top_k
        sparse_k = self._settings.sparse_top_k
        target_k = final_k or self._settings.final_top_k

        # Run dense (network I/O) and sparse (CPU) retrievers concurrently for lower latency.
        dense_hits, sparse_hits = await asyncio.gather(
            self._dense_search(query=query, k=dense_k, doc_id_filter=doc_id_filter),
            asyncio.to_thread(self._sparse_bm25_search_sync, query, sparse_k, doc_id_filter),
        )

        rrf_k = self._settings.rrf_k
        w_dense = self._settings.dense_weight
        w_sparse = self._settings.sparse_weight

        # Merge candidates keyed by deterministic `chunk_uid`.
        fused: dict[str, dict[str, Any]] = {}

        for rank, (doc, similarity) in enumerate(dense_hits, start=1):
            meta = doc.metadata or {}
            uid = str(meta.get("chunk_uid") or f"{meta.get('doc_id')}_{meta.get('chunk_index', 0)}")
            entry = fused.setdefault(
                uid,
                {
                    "chunk_uid": uid,
                    "doc_id": str(meta.get("doc_id", "unknown")),
                    "source": str(meta.get("source", "unknown")),
                    "section": meta.get("section") if isinstance(meta.get("section"), str) else None,
                    "page": meta.get("page") if isinstance(meta.get("page"), int) else None,
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "content": doc.page_content,
                    "dense_similarity": None,
                    "bm25_score": None,
                    "rrf_score": 0.0,
                    "retrieval_sources": [],
                },
            )
            entry["dense_similarity"] = similarity
            entry["rrf_score"] += w_dense / (rrf_k + rank)
            if "dense" not in entry["retrieval_sources"]:
                entry["retrieval_sources"].append("dense")

        for rank, (record, bm25_score) in enumerate(sparse_hits, start=1):
            meta = record.metadata
            uid = record.chunk_uid
            entry = fused.setdefault(
                uid,
                {
                    "chunk_uid": uid,
                    "doc_id": record.doc_id,
                    "source": str(meta.get("source", "unknown")),
                    "section": meta.get("section") if isinstance(meta.get("section"), str) else None,
                    "page": meta.get("page") if isinstance(meta.get("page"), int) else None,
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "content": record.content,
                    "dense_similarity": None,
                    "bm25_score": None,
                    "rrf_score": 0.0,
                    "retrieval_sources": [],
                },
            )
            entry["bm25_score"] = bm25_score
            entry["rrf_score"] += w_sparse / (rrf_k + rank)
            if "bm25" not in entry["retrieval_sources"]:
                entry["retrieval_sources"].append("bm25")

        ranked = sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)
        for item in ranked:
            item["rrf_score"] = round(item["rrf_score"], 6)

        return ranked[:target_k]