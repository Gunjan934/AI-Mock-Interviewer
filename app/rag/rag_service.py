"""High-level RAG services (retrieval + grounded generation/evaluation assistance).

Uses the existing NVIDIA-backed AI service/prompt registry. RAG must remain
disabled by default and callers should gate usage via config/feature flag.
"""
from __future__ import annotations

import logging
from typing import Any

from app.ai.client import extract_json
from app.rag.config import get_rag_config
from app.rag.context_builder import build_context
from app.rag.exceptions import RAGError, RAGGenerationError, RetrievalError
from app.rag.retriever import retrieve

logger = logging.getLogger(__name__)


def _is_enabled(app=None) -> bool:
    try:
        if app is not None:
            return bool(app.config.get("RAG_ENABLED", False))
        from flask import current_app
        return bool(current_app.config.get("RAG_ENABLED", False))
    except Exception:
        return False


def retrieve_context(query: str, *, user_id: int, collection: str | None = None, document_ids=None, top_k=None, app=None) -> dict[str, Any]:
    cfg = get_rag_config(app)
    retrieval = retrieve(
        query,
        user_id=user_id,
        collection=collection,
        document_ids=document_ids,
        top_k=top_k,
        config=cfg,
    )
    built = build_context(retrieval, max_chars=int(cfg.get("RAG_MAX_CONTEXT_CHARS", 6000)))
    return {"retrieval": retrieval, "context": built}


def _generate_json(ai_service, prompt_name: str, context: dict, *, temperature: float = 0.1, max_tokens: int = 1200) -> dict[str, Any]:
    result = ai_service.complete(
        "",
        prompt_name=prompt_name,
        prompt_context=context,
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=True,
        use_fallback=False,
    )
    raw = (result.raw or {}).get("parsed")
    if raw is None:
        raw = extract_json(getattr(result, "content", "") or "")
    if raw is None:
        if isinstance((result.raw or {}).get("parsed"), dict):
            return (result.raw or {})["parsed"]
        raise RAGGenerationError("Model response was not valid JSON.")
    if isinstance(raw, list):
        raw = next((x for x in raw if isinstance(x, dict)), None)
    if not isinstance(raw, dict):
        raise RAGGenerationError("Model response JSON was not an object.")
    return raw


def grounded_answer(query: str, *, user_id: int, ai_service, collection: str | None = None, document_ids=None, top_k=None, app=None) -> dict[str, Any]:
    ctx = retrieve_context(query, user_id=user_id, collection=collection, document_ids=document_ids, top_k=top_k, app=app)
    if ctx["context"].get("status") == "NO_RELEVANT_CONTEXT" or not ctx["context"].get("has_context"):
        return {
            "ok": True,
            "grounded": False,
            "insufficient_context": True,
            "answer": "I could not find sufficiently relevant information in the selected knowledge base for this question.",
            "sources": [],
            "retrieval": ctx["retrieval"],
            "context": ctx["context"],
        }
    try:
        payload = _generate_json(ai_service, "rag.answer_generation", {
            "question": query,
            "context": ctx["context"]["context_text"],
        }, temperature=0.1, max_tokens=1200)
    except Exception as e:
        raise RAGGenerationError(f"Grounded answer generation failed: {e}") from e
    payload.update({
        "ok": True,
        "grounded": not bool(payload.get("insufficient_context", False)),
        "sources": ctx["context"].get("sources", []),
        "retrieval": ctx["retrieval"],
        "context": ctx["context"],
    })
    return payload


def rag_interview_question(*, user_id: int, ai_service, role: str, category: str, difficulty: str, topic: str = "", collection: str | None = None, app=None) -> dict[str, Any]:
    query = f"{role} {category} {topic}".strip() or role or "interview question"
    ctx = retrieve_context(query, user_id=user_id, collection=collection, app=app)
    if ctx["context"].get("status") == "NO_RELEVANT_CONTEXT" or not ctx["context"].get("has_context"):
        return {"grounded": False, "insufficient_context": True, "retrieval": ctx["retrieval"], "context": ctx["context"], "question": None}
    try:
        payload = _generate_json(ai_service, "rag.interview_question_generation", {
            "role": role, "category": category, "difficulty": difficulty, "topic": topic or "(none)",
            "context": ctx["context"]["context_text"],
        }, temperature=0.4, max_tokens=700)
    except Exception as e:
        raise RAGGenerationError(f"RAG question generation failed: {e}") from e
    payload.update({"sources": ctx["context"].get("sources", []), "retrieval": ctx["retrieval"], "context": ctx["context"]})
    return payload


def rag_answer_feedback(*, user_id: int, ai_service, question: str, candidate_answer: str, collection: str | None = None, app=None) -> dict[str, Any]:
    query = question or "interview answer feedback"
    ctx = retrieve_context(query, user_id=user_id, collection=collection, app=app)
    if ctx["context"].get("status") == "NO_RELEVANT_CONTEXT" or not ctx["context"].get("has_context"):
        return {"available": False, "insufficient_context": True, "sources": [], "retrieval": ctx["retrieval"], "context": ctx["context"]}
    try:
        payload = _generate_json(ai_service, "rag.answer_feedback", {
            "question": question,
            "candidate_answer": candidate_answer,
            "context": ctx["context"]["context_text"],
        }, temperature=0.1, max_tokens=1200)
    except Exception as e:
        raise RAGGenerationError(f"RAG feedback generation failed: {e}") from e
    payload.update({"available": True, "sources": ctx["context"].get("sources", []), "retrieval": ctx["retrieval"], "context": ctx["context"]})
    return payload
