"""Embedding generation and Chroma indexing for the Knowledge Gap Detector.

Reuses the existing embedding model (``app.rag.embeddings``) and persistent
Chroma store (``app.rag.vector_store``). Every chunk is stored with
``user_id`` + ``analysis_id`` + ``document_id`` metadata so retrieval can be
restricted to the current candidate's own analysis: documents from different
users or different analyses never mix.
"""
from __future__ import annotations

import logging

from flask import current_app
from langchain.schema import Document

from app.knowledge_gap.chunking import DocumentChunk
from app.rag.config import get_rag_config
from app.rag.embeddings import get_embeddings
from app.rag.vector_store import get_store, where_and

logger = logging.getLogger(__name__)

_BATCH_SIZE = 64


def get_gap_collection() -> str:
    return current_app.config.get("KNOWLEDGE_GAP_COLLECTION_NAME", "interview_knowledge_gap")


def get_gap_store(app=None):
    app = app or current_app
    cfg = get_rag_config(app)
    return get_store(
        cfg.get("RAG_VECTOR_STORE_PATH"),
        app.config.get("KNOWLEDGE_GAP_COLLECTION_NAME", "interview_knowledge_gap"),
        embedding_function=get_embeddings(cfg.get("RAG_EMBEDDING_MODEL")),
        distance_metric=cfg.get("RAG_DISTANCE_METRIC", "cosine"),
    )


def index_chunks(chunks: list[DocumentChunk], *, analysis_id: int, user_id: int, app=None) -> int:
    """Embed and store *chunks*; returns the number of indexed chunks.

    Any previous vectors for this analysis/user are deleted first so re-runs
    are idempotent and never leave duplicate or stale chunks behind.
    """
    app = app or current_app
    if not chunks:
        return 0
    store = get_gap_store(app)
    delete_analysis_vectors(analysis_id, user_id, app=app)
    documents: list[Document] = []
    ids: list[str] = []
    for i, chunk in enumerate(chunks):
        meta = {k: v for k, v in (chunk.metadata or {}).items() if v is not None}
        documents.append(Document(page_content=chunk.text, metadata=meta))
        ids.append(f"gap_{analysis_id}_{meta.get('document_id', 0)}_{i}")
    for start in range(0, len(documents), _BATCH_SIZE):
        store.add_documents(
            documents=documents[start:start + _BATCH_SIZE],
            ids=ids[start:start + _BATCH_SIZE],
        )
    return len(documents)


def delete_analysis_vectors(analysis_id: int, user_id: int, app=None) -> None:
    app = app or current_app
    try:
        store = get_gap_store(app)
        store.delete(where=where_and({"analysis_id": int(analysis_id)}, {"user_id": int(user_id)}))
    except Exception as e:  # noqa: BLE001 - cleanup must never break the request
        logger.warning("Failed to delete gap vectors analysis=%s: %s", analysis_id, e)


def delete_document_vectors(analysis_id: int, document_id: int, user_id: int, app=None) -> None:
    app = app or current_app
    try:
        store = get_gap_store(app)
        store.delete(where=where_and(
            {"analysis_id": int(analysis_id)},
            {"document_id": int(document_id)},
            {"user_id": int(user_id)},
        ))
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to delete gap vectors document=%s: %s", document_id, e)


def load_analysis_chunks(analysis_id: int, user_id: int, app=None) -> list[dict]:
    """Return every stored chunk for one analysis (used for keyword matching)."""
    app = app or current_app
    try:
        store = get_gap_store(app)
        payload = store.get(
            where=where_and({"analysis_id": int(analysis_id)}, {"user_id": int(user_id)}),
            include=["documents", "metadatas"],
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to load gap chunks analysis=%s: %s", analysis_id, e)
        return []
    documents = (payload or {}).get("documents") or []
    metadatas = (payload or {}).get("metadatas") or []
    ids = (payload or {}).get("ids") or []
    out = []
    for i, text in enumerate(documents):
        meta = dict(metadatas[i] or {}) if i < len(metadatas) else {}
        out.append({
            "chunk_id": ids[i] if i < len(ids) else meta.get("chunk_id"),
            "text": text or "",
            "metadata": meta,
        })
    return out


def store_count(app=None) -> int:
    try:
        return int(get_gap_store(app)._collection.count())  # type: ignore[union-attr]
    except Exception:
        return 0
