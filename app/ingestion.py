"""
Structure-Aware Document Ingestion & Contextual Chunking Pipeline.

AI Engineering Concepts in This File:
1. Structure-Aware Chunking (MarkdownHeaderTextSplitter):
   Naive fixed-size splitting blindly slices through headings and tables. By splitting
   Markdown on `#`, `##`, and `###` boundaries first, every chunk knows *which section*
   it came from (e.g., `NovaTech Handbook > Incident Response`).
2. Contextual Chunk Headers (Inspired by Contextual Retrieval):
   A standalone chunk saying "Unused funds do not roll over" loses its subject when retrieved
   in isolation. Prepending `[Document: handbook.md | Section: Equipment & Learning Stipend]`
   directly onto the chunk text boosts BOTH dense semantic similarity AND sparse BM25 recall.
3. In-Memory Security Validation:
   Files are streamed in 1 MB chunks with a hard byte ceiling (prevents OOM DoS), validated
   by magic bytes (`%PDF-`), checked for encryption/scanned images, and never written to disk.
"""

# hashlib: Cryptographic SHA-256 hashing for deterministic doc IDs and duplicate-upload detection.
import hashlib

# io: Provides `BytesIO`, an in-memory byte stream so `pypdf` parses uploads without touching disk.
import io

# pathlib.Path: Extracts base filenames safely (strips directory traversal like `../../etc/passwd`).
from pathlib import Path

# re: Regular expressions for filename sanitization and whitespace normalization.
import re

# fastapi.HTTPException: Raises clean JSON HTTP error responses (400, 413, 415, 422).
# fastapi.UploadFile: Async multipart file stream from FastAPI endpoints.
# fastapi.status: Named HTTP status code constants for readability.
from fastapi import HTTPException, UploadFile, status

# langchain_core.documents.Document: Standard LangChain text + metadata wrapper.
from langchain_core.documents import Document

# langchain_text_splitters.MarkdownHeaderTextSplitter: Splits Markdown by header hierarchy
# while copying header titles into each section's metadata dictionary.
# langchain_text_splitters.RecursiveCharacterTextSplitter: Splits large sections into bounded
# chunks along paragraph -> line -> sentence -> word boundaries with overlap.
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

# pypdf.PdfReader: Pure-Python PDF reader that extracts text page-by-page.
# pypdf.errors.PdfReadError: Specific exception raised for corrupted/malformed PDFs.
from pypdf import PdfReader
from pypdf.errors import PdfReadError


ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
PDF_MAGIC_BYTES = b"%PDF-"
READ_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming read blocks
MIN_CHUNK_CHARS = 20

_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._ -]")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")

# Header hierarchy parsed when ingesting Markdown (.md) documentation.
_MARKDOWN_HEADERS = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]


def sanitize_filename(raw_filename: str | None) -> tuple[str, str]:
    """Strips path traversal segments, enforces safe characters, and verifies extension allowlist."""
    if not raw_filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must include a filename.",
        )

    base_name = Path(raw_filename).name.strip()
    safe_name = _SAFE_FILENAME_RE.sub("_", base_name)
    extension = Path(safe_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{extension or 'none'}'. Allowed: {allowed}.",
        )

    return safe_name, extension


async def read_upload_bounded(upload_file: UploadFile, max_bytes: int) -> bytes:
    """Streams uploaded bytes in 1 MB blocks and aborts immediately if `max_bytes` is exceeded."""
    blocks: list[bytes] = []
    total = 0

    while True:
        block = await upload_file.read(READ_CHUNK_BYTES)
        if not block:
            break
        total += len(block)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.",
            )
        blocks.append(block)

    if total == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    return b"".join(blocks)


def compute_doc_id(filename: str) -> str:
    """Stable 16-char hex identifier derived from the normalized filename."""
    return hashlib.sha256(filename.lower().encode("utf-8")).hexdigest()[:16]


def compute_sha256(data: bytes) -> str:
    """Cryptographic fingerprint of file bytes used for zero-cost idempotent re-uploads."""
    return hashlib.sha256(data).hexdigest()


def _clean_text(text: str) -> str:
    """Strips null bytes and collapses excessive vertical whitespace."""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    return _EXCESS_NEWLINES_RE.sub("\n\n", cleaned).strip()


def _build_section_breadcrumb(meta: dict[str, str]) -> str:
    """Joins Markdown header metadata (`h1`, `h2`, `h3`) into a readable breadcrumb."""
    parts = [meta[k].strip() for k in ("h1", "h2", "h3") if meta.get(k)]
    return " > ".join(parts) if parts else "General"


def extract_documents(file_bytes: bytes, filename: str, extension: str) -> list[Document]:
    """
    Extracts structured LangChain `Document` objects from PDF, Markdown, or plain text bytes.
    CPU-bound: always invoke via `asyncio.to_thread` from async FastAPI handlers.
    """
    if extension == ".pdf":
        if not file_bytes.startswith(PDF_MAGIC_BYTES):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid PDF signature (file does not start with %PDF-).",
            )

        try:
            reader = PdfReader(io.BytesIO(file_bytes))
        except PdfReadError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Corrupted or unreadable PDF: {exc}",
            ) from exc

        if reader.is_encrypted:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Encrypted/password-protected PDFs are not supported.",
            )

        docs: list[Document] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = _clean_text(page.extract_text() or "")
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "page": page_num},
                    )
                )

        if not docs:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No extractable text found in PDF (likely a scanned image-only PDF requiring OCR).",
            )
        return docs

    # Decode Markdown or plain text (utf-8-sig strips BOM headers automatically).
    try:
        decoded = _clean_text(file_bytes.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Text/Markdown file must be valid UTF-8 encoded.",
        ) from exc

    if not decoded:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded file contains only whitespace.",
        )

    if extension == ".md":
        md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=_MARKDOWN_HEADERS,
            strip_headers=True,
        )
        section_docs = md_splitter.split_text(decoded)
        structured_docs: list[Document] = []
        for sec in section_docs:
            content = _clean_text(sec.page_content)
            if not content:
                continue
            breadcrumb = _build_section_breadcrumb(sec.metadata)
            structured_docs.append(
                Document(
                    page_content=content,
                    metadata={"source": filename, "section": breadcrumb},
                )
            )
        if structured_docs:
            return structured_docs

    return [Document(page_content=decoded, metadata={"source": filename, "section": "General"})]


def chunk_documents(
    raw_docs: list[Document],
    doc_id: str,
    content_sha256: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """
    Splits extracted sections/pages into overlapping chunks and enriches each chunk with:
    1. A Contextual Header prepended to `page_content` (improves BM25 + dense vector recall).
    2. Deterministic `chunk_uid` (`{doc_id}_{idx}`) used to fuse ChromaDB + BM25 results cleanly.
    3. Strict Chroma-safe metadata (no `None` values).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        strip_whitespace=True,
    )
    split_docs = splitter.split_documents(raw_docs)

    meaningful = [d for d in split_docs if len(d.page_content) >= MIN_CHUNK_CHARS]
    final_docs = meaningful if meaningful else split_docs

    enriched: list[Document] = []
    for idx, chunk in enumerate(final_docs):
        source = str(chunk.metadata.get("source", "unknown"))
        section = chunk.metadata.get("section")
        page = chunk.metadata.get("page")

        # Build concise contextual header so isolated chunks never lose their topic/document context.
        header_parts = [f"Document: {source}"]
        if isinstance(section, str) and section:
            header_parts.append(f"Section: {section}")
        if isinstance(page, int):
            header_parts.append(f"Page: {page}")
        contextual_header = f"[{' | '.join(header_parts)}]"

        contextualized_content = f"{contextual_header}\n{chunk.page_content}"

        # ChromaDB only allows primitive metadata values: str, int, float, bool.
        meta: dict[str, str | int | float | bool] = {
            "chunk_uid": f"{doc_id}_{idx}",
            "doc_id": doc_id,
            "source": source,
            "chunk_index": idx,
            "content_sha256": content_sha256,
        }
        if isinstance(section, str) and section:
            meta["section"] = section
        if isinstance(page, int):
            meta["page"] = page

        enriched.append(Document(page_content=contextualized_content, metadata=meta))

    return enriched