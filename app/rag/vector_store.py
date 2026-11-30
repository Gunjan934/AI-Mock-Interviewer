"""Persistent ChromaDB vector store backed by LangChain's Chroma integration.

``get_store`` returns a ``langchain_chroma.Chroma`` instance pointed at a
persistent directory (``RAG_VECTOR_STORE_PATH``, default ``instance/vector_store``),
so indexed documents survive application restarts. The store is created via
LangChain (``langchain_chroma.Chroma``) rather than driving ``chromadb``
directly.

Chroma stores each embedded text together with the metadata dict passed at
ingestion time (``job_id``, ``document_id``, ``user_id``, ``collection``, ...).
Similarity search converts the configured distance (cosine by default) into a
similarity score; the ``distance_metric`` is recorded in the collection
metadata (``hnsw:space``).
"""
from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma

_store_cache: dict[str, Chroma] = {}


def get_store(
    persist_path: str | Path,
    collection_name: str,
    embedding_function=None,
    distance_metric: str = "cosine",
) -> Chroma:
    """Return the (cached) Chroma store for *collection_name* at *persist_path*.

    ``embedding_function`` is a LangChain ``Embeddings`` object; it is used by
    the store to embed texts during ``add_documents`` and to embed query text
    during searches. Pass the result of ``app.rag.embeddings.get_embeddings``.
    """
    path = str(Path(persist_path))
    key = f"{path}::{collection_name}"
    if key in _store_cache:
        return _store_cache[key]
    Path(path).mkdir(parents=True, exist_ok=True)
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function,
        persist_directory=path,
        collection_metadata={"hnsw:space": distance_metric or "cosine"},
    )
    _store_cache[key] = store
    return store


def clear_store_cache() -> None:
    """Drop cached store instances (used by tests; new instances are created on demand)."""
    _store_cache.clear()


def where_and(*conditions) -> dict:
    """Combine Chroma ``where`` conditions with ``$and`` when there are several.

    chromadb requires a ``where`` filter to hold exactly one operator, so
    ``{"a": 1, "b": 2}`` is invalid — multiple conditions must be wrapped in
    ``{"$and": [...]}``.
    """
    conds = [c for c in conditions if c]
    if not conds:
        return {}
    if len(conds) == 1:
        return conds[0]
    return {"$and": conds}


def store_count(store: Chroma) -> int:
    """Return the number of stored documents in a Chroma store (helper for tests/ops)."""
    try:
        return int(store._collection.count())  # type: ignore[union-attr]
    except Exception:
        return 0
