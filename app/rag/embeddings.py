"""Embedding generation via LangChain's HuggingFaceEmbeddings.

``HuggingFaceEmbeddings`` wraps a sentence-transformer model. Text is turned
into a numerical vector by the model's neural network: each token is looked up
in an embedding table, and the per-token vectors are averaged (weighted by
attention over the context) into one vector per input string. The vectors live
in the same space the vector store indexes, so "similar" texts produce similar
vectors (cosine similarity is high).

The model is loaded lazily on first use and cached per process, so the app does
not reload it for every query/chunk.

``embed_documents`` vectorizes many texts at once (used when indexing job
descriptions), ``embed_query`` vectorizes one text (used for a resume query).
"""
from __future__ import annotations

from langchain_huggingface import HuggingFaceEmbeddings

from app.rag.config import get_rag_config

_embeddings_cache: dict[str, HuggingFaceEmbeddings] = {}


def get_embeddings(model_name: str | None = None) -> HuggingFaceEmbeddings:
    """Return the cached ``HuggingFaceEmbeddings`` for *model_name*.

    When *model_name* is omitted, the configured ``RAG_EMBEDDING_MODEL`` is
    used (``sentence-transformers/all-MiniLM-L6-v2`` by default).
    """
    if model_name is None:
        model_name = get_rag_config().get("RAG_EMBEDDING_MODEL")
    if not model_name:
        raise ValueError("No embedding model name configured (RAG_EMBEDDING_MODEL).")
    model = _embeddings_cache.get(model_name)
    if model is None:
        model = HuggingFaceEmbeddings(model_name=model_name)
        _embeddings_cache[model_name] = model
    return model
