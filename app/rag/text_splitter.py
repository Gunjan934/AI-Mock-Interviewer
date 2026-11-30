"""Text splitting with LangChain's ``RecursiveCharacterTextSplitter``.

Why split at all: a whole resume or job description is usually longer than the
context a language model handles comfortably, and one oversized block also makes
retrieval granularity coarse — you cannot match "Python experience" to one
paragraph if the splitter dumps a 10-page resume into one Document.

``RecursiveCharacterTextSplitter`` recursively tries its separators (paragraph,
sentence, word) so chunks stay natural, and ``chunk_overlap`` repeats the tail
of one chunk at the start of the next so context around a boundary is not lost.
The defaults (800/150) are configured via ``RAG_CHUNK_SIZE`` /
``RAG_CHUNK_OVERLAP`` in ``app/rag/config.py``.
"""
from __future__ import annotations

from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.config import get_rag_config

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


def build_splitter(chunk_size: int | None = None, chunk_overlap: int | None = None) -> RecursiveCharacterTextSplitter:
    """Create a splitter with configurable size/overlap (defaults 800/150)."""
    cfg = get_rag_config()
    size = int(chunk_size if chunk_size is not None else cfg.get("RAG_CHUNK_SIZE", DEFAULT_CHUNK_SIZE))
    overlap = int(chunk_overlap if chunk_overlap is not None else cfg.get("RAG_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP))
    if size <= 0:
        size = DEFAULT_CHUNK_SIZE
    if overlap < 0:
        overlap = 0
    # overlap must be smaller than the chunk, otherwise chunks would loop.
    overlap = min(overlap, max(0, size - 50))
    return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)


def split_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split a list of ``Document`` objects into smaller chunks.

    The splitter returns new ``Document`` objects whose ``page_content`` is the
    chunk text and whose ``metadata`` is a copy of the original document's
    metadata (plus split metadata). Empty chunks are filtered out.
    """
    if not documents:
        return []
    splitter = build_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(documents)
    return [c for c in chunks if (c.page_content or "").strip()]
