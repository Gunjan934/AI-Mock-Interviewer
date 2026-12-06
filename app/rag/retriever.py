"""Semantic retriever for RAG (LangChain Chroma, with user isolation).

``retrieve`` embeds the query text via the store's embedding function (a
LangChain ``Embeddings`` object), runs a vector search over the Chroma
collection, converts the returned distances into similarity scores with
``app.nlp.similarity.distance_to_similarity`` and returns a dict with
``status``/``query``/``results``/``count`` for the knowledge-base UI and
``context_builder``.

Deduplication: vector stores can return several chunks that belong to the same
document. Results are deduplicated by their normalized text so callers do not
get the same document repeatedly.
"""
from __future__ import annotations

from typing import Any

from app.nlp.similarity import distance_to_similarity
from app.rag.config import get_rag_config
from app.rag.embeddings import get_embeddings
from app.rag.exceptions import RetrievalError
from app.rag.vector_store import get_store


def _as_scalar(value) -> Any:
    """Convert digit-like strings to int for metadata that Chroma may store as str."""
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return value


def build_where_filter(user_id, collection=None, document_ids=None) -> dict:
    """Build the Chroma ``where`` filter used for user isolation and narrowing."""
    conds = [{"user_id": _as_scalar(user_id)}]
    if collection:
        conds.append({"collection": str(collection)})
    if document_ids:
        conds.append({"document_id": {"$in": [_as_scalar(i) for i in document_ids]}})
    return conds[0] if len(conds) == 1 else {"$and": conds}


def retrieve(
    query: str,
    *,
    user_id: int,
    collection: str | None = None,
    document_ids: list[int | str] | None = None,
    top_k: int | None = None,
    similarity_threshold: float | None = None,
    config: dict | None = None,
    store_collection: str | None = None,
) -> dict[str, Any]:
    """Return retrieval results for *query* as a dict (status, results, ...).

    ``store_collection`` selects the Chroma collection to search (defaults to
    ``RAG_COLLECTION_NAME``); ``collection`` is the metadata filter inside it.
    """
    cfg = config or get_rag_config()
    query = (query or "").strip()
    if not query:
        raise RetrievalError("Search query cannot be empty.")
    top_k = int(top_k or cfg.get("RAG_TOP_K", 5))
    threshold = cfg.get("RAG_SIMILARITY_THRESHOLD", 0.35) if similarity_threshold is None else float(similarity_threshold)
    metric = cfg.get("RAG_DISTANCE_METRIC", "cosine")

    store = get_store(
        cfg.get("RAG_VECTOR_STORE_PATH"),
        store_collection or cfg.get("RAG_COLLECTION_NAME", "interview_knowledge"),
        embedding_function=get_embeddings(cfg.get("RAG_EMBEDDING_MODEL")),
    )
    where = build_where_filter(user_id, collection=collection, document_ids=document_ids)

    try:
        pairs = store.similarity_search_with_score(query, k=top_k, filter=where)
    except Exception as e:
        raise RetrievalError(f"Vector search failed: {e}") from e

    results: list[dict[str, Any]] = []
    seen_text: set[str] = set()
    for doc, dist in pairs:
        text = (doc.page_content or "").strip()
        if not text:
            continue
        norm = " ".join(text.split()).lower()
        if norm in seen_text:
            continue
        sim = distance_to_similarity(dist, metric=metric)
        if sim is not None and sim < threshold:
            continue
        seen_text.add(norm)
        meta = dict(doc.metadata or {})
        results.append({
            "chunk_id": str(meta.get("chunk_id") or f"chunk_{len(results)}"),
            "text": text,
            "metadata": meta,
            "distance": dist,
            "similarity": sim,
        })

    return {
        "status": "ok" if results else "NO_RELEVANT_CONTEXT",
        "query": query,
        "results": results,
        "count": len(results),
        "top_k": top_k,
        "similarity_threshold": threshold,
        "distance_metric": metric,
    }
