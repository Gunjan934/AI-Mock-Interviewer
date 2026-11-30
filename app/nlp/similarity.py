"""Similarity helpers.

The only similarity calculation in the current project converts ChromaDB's
cosine distance into a 0-1 similarity score. No TF-IDF cosine or embedding
helper is added here yet; that belongs to a later stage when it is actually
needed.
"""


def distance_to_similarity(distance: float | None, metric: str = "cosine") -> float | None:
    """Convert a vector-store distance into a similarity score.

    Chroma cosine space returns distance = 1 - cosine_similarity, so the
    conversion is ``1 - distance``. Other metrics use a safe inverse score.
    Behaviour is unchanged from ``app.rag.retriever``.
    """
    if distance is None:
        return None
    try:
        d = float(distance)
    except Exception:
        return None
    if metric == "cosine":
        return max(0.0, min(1.0, 1.0 - d))
    return 1.0 / (1.0 + max(0.0, d))
