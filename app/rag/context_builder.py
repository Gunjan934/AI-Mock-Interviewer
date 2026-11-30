"""Build grounded LLM context from retrieved chunks."""
from __future__ import annotations

from typing import Any


def build_context(retrieval: dict[str, Any], *, max_chars: int = 6000) -> dict[str, Any]:
    results = retrieval.get("results") or []
    parts = []
    sources = []
    used = 0
    for i, r in enumerate(results, 1):
        text = (r.get("text") or "").strip()
        meta = r.get("metadata") or {}
        doc_name = meta.get("document_name") or meta.get("filename") or meta.get("source") or "Unknown document"
        page = meta.get("page_number") or meta.get("page")
        section = meta.get("section") or meta.get("heading")
        header = f"[Source {i}] {doc_name}"
        if page is not None:
            header += f" (page {page})"
        if section:
            header += f" — {section}"
        block = f"{header}\n{text}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
        sources.append({
            "source_index": i,
            "chunk_id": r.get("chunk_id"),
            "document_id": meta.get("document_id"),
            "document_name": doc_name,
            "page_number": page,
            "section": section,
            "similarity": r.get("similarity"),
            "distance": r.get("distance"),
        })
    context_text = "\n\n---\n\n".join(parts)
    return {
        "context_text": context_text,
        "sources": sources,
        "has_context": bool(parts),
        "status": retrieval.get("status"),
    }
