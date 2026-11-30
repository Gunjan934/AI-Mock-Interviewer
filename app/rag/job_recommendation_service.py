"""Resume → job recommendation service.

Orchestrates the full flow for the UI:

``latest resume`` -> ``build_resume_query`` (existing heuristic parsing) ->
``retrieve_jobs_for_resume_query`` (LangChain retriever over the job store) ->
``build_job_matching_chain`` (LCEL: retriever -> prompt -> LLM -> parser) ->
``extract_json`` + normalization -> recommendation dict.
"""
from __future__ import annotations

import logging
from typing import Any

from langchain.schema import Document

from app.ai.client import extract_json
from app.models.resume import Resume
from app.rag.config import get_rag_config
from app.rag.exceptions import RAGGenerationError
from app.rag.job_recommendation_chain import (
    build_job_matching_chain,
    format_docs,
    retrieve_jobs_for_resume_query,
)
from app.services.resume_service import extract_basic_facts

logger = logging.getLogger(__name__)


def get_latest_resume(user_id: int, app=None, resume_id=None):
    """Return the user's latest (or requested) ``Resume`` row, or None."""
    q = Resume.query.filter_by(user_id=user_id)
    if resume_id is not None:
        q = q.filter_by(id=int(resume_id))
    return q.order_by(Resume.id.desc()).first()


def _as_str(value) -> str:
    if not isinstance(value, str):
        return str(value or "").strip()
    return value.strip()


def build_resume_query(resume: Resume) -> str:
    """Prepare the resume information used as the retrieval query.

    Reuses the existing heuristic parser (``extract_basic_facts``) — skills,
    education and experience from ``resume.raw_text`` are extracted the same
    way the Resume pages display them.
    """
    facts = extract_basic_facts((resume.raw_text or "").strip())
    parts = []
    for key in ("name", "skills", "education", "experience"):
        value = _as_str(facts.get(key))
        if value:
            parts.append(f"{key.replace('_', ' ').capitalize()}: {value}")
    return "\n".join(parts).strip()


def normalize_recommendations(payload) -> list[dict]:
    """Validate and normalize the LLM payload into a list of clean dicts.

    Never assumes valid JSON (the model may return anything); malformed entries
    are skipped and types are coerced to strings/lists so the UI can render
    safely.
    """
    if not isinstance(payload, dict):
        raise RAGGenerationError("Job recommendation response was not a JSON object.")
    if payload.get("no_suitable_jobs_found") is True:
        return []
    recs = payload.get("recommendations") or []
    if not isinstance(recs, list):
        raise RAGGenerationError("Job recommendation 'recommendations' is not a list.")
    out = []
    for r in recs:
        if not isinstance(r, dict):
            continue
        out.append({
            "job_id": r.get("job_id"),
            "job_title": _as_str(r.get("job_title")),
            "company": _as_str(r.get("company")),
            "match_explanation": _as_str(r.get("match_explanation")),
            "matching_skills": [s for s in (r.get("matching_skills") or []) if isinstance(s, str)][:10],
            "missing_skills": [s for s in (r.get("missing_skills") or []) if isinstance(s, str)][:10],
            "experience_compatibility": _as_str(r.get("experience_compatibility")),
            "suggested_preparation": [s for s in (r.get("suggested_preparation") or []) if isinstance(s, str)][:5],
        })
    return out


def recommend_jobs(user_id: int, app=None, resume_id=None, top_k=None, llm=None) -> dict:
    """Run the resume → job recommendation flow and return structured results."""
    cfg = get_rag_config(app)
    top_k = int(top_k or cfg.get("RAG_TOP_K", 5))

    resume = get_latest_resume(user_id, app=app, resume_id=resume_id)
    if resume is None:
        return {"ok": True, "no_matches": True, "reason": "no_resume_uploaded", "resume_id": None,
                "recommendations": [], "sources": [], "candidate_summary": "", "retrieval_count": 0}
    if not (resume.raw_text or "").strip():
        return {"ok": True, "no_matches": True, "reason": "resume_text_empty", "resume_id": resume.id,
                "recommendations": [], "sources": [], "candidate_summary": "", "retrieval_count": 0}

    # 1-3. Resume -> query, retrieve job documents via the LangChain retriever.
    query = build_resume_query(resume)
    documents = retrieve_jobs_for_resume_query(query, app=app, top_k=top_k)
    sources = [
        {"job_id": (d.metadata or {}).get("job_id"),
         "job_title": (d.metadata or {}).get("job_title"),
         "company": (d.metadata or {}).get("company") or ""}
        for d in documents
    ]
    if not documents:
        # Meaningful no-match response when the index is empty/no relevant jobs.
        return {"ok": True, "no_matches": True, "reason": "job_index_empty", "resume_id": resume.id,
                "recommendations": [], "sources": [], "candidate_summary": query, "retrieval_count": 0}

    # 4-7. Build the LCEL chain (retriever -> prompt -> LLM) and invoke it.
    chain = build_job_matching_chain(app=app, llm=llm, top_k=top_k)
    try:
        raw = chain.invoke({"resume_summary": query, "context": format_docs(documents)})
    except Exception as e:
        # LLM/API errors surface as a clear error payload for the UI.
        logger.warning("Job recommendation LLM call failed: %s", e)
        return {
            "ok": False,
            "error": f"The job recommendation model is unavailable: {e}",
            "resume_id": resume.id,
            "recommendations": [],
            "sources": sources,
            "candidate_summary": query,
            "retrieval_count": len(documents),
        }
    payload = extract_json(raw if isinstance(raw, str) else str(raw))
    if not isinstance(payload, dict):
        raise RAGGenerationError("Job recommendation model response was not valid JSON.")
    return {
        "ok": True,
        "no_matches": bool(payload.get("no_suitable_jobs_found") is True),
        "resume_id": resume.id,
        "resume_filename": resume.filename,
        "resume_status": resume.status,
        "candidate_summary": _as_str(payload.get("candidate_summary")) or query,
        "recommendations": normalize_recommendations(payload),
        "suggested_learning_actions": [
            s for s in (payload.get("suggested_learning_actions") or []) if isinstance(s, str)
        ][:10],
        "sources": sources,
        "retrieval_count": len(documents),
    }
