"""Hybrid evidence retrieval for each job requirement.

For every extracted requirement the detector searches the candidate's own
indexed documents (resume + optional supporting documents):

* **semantic retrieval** - embeddings + Chroma similarity search, filtered by
  ``user_id`` and ``analysis_id`` so another candidate's documents can never
  be returned;
* **keyword retrieval** - word-boundary alias matching over the analysis'
  stored chunks (``RAG`` also matches ``retrieval augmented generation``),
  which complements embeddings for exact technology names.

Every hit keeps its document name/type, PDF page number, section heading and
similarity score. Nothing is synthesized: if no passage is found, the result
is an empty list and the skill is reported as not demonstrated.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.knowledge_gap.ingestion import load_analysis_chunks
from app.knowledge_gap.preprocessing import aliases_for_skill, contains_alias
from app.knowledge_gap.requirement_analyzer import Requirement
from app.rag.retriever import retrieve

logger = logging.getLogger(__name__)

_STRONG_SECTIONS = {"experience", "projects", "achievements", "implementation", "responsibilities"}


@dataclass
class EvidenceHit:
    text: str
    document_id: int | None
    document_name: str
    document_type: str
    page_number: int | None
    section: str | None
    similarity: float
    match_type: str  # semantic | keyword | hybrid
    chunk_id: str | None = None


def build_query(requirement: Requirement) -> str:
    if requirement.kind == "experience":
        return "professional experience years work history projects responsibilities"
    if requirement.kind == "education":
        return f"{requirement.skill} education degree university coursework"
    if requirement.kind == "soft":
        return f"{requirement.skill} teamwork collaboration communication leadership"
    return f"{requirement.skill} {requirement.category} project implementation experience"


def query_variants(requirement: Requirement) -> list[str]:
    """Several retrieval phrasings improve recall without changing the model.

    The first variant is contextual; the others are the bare skill and
    skill+category so a short skills-list mention is not out-ranked by long
    prose chunks.
    """
    variants = [build_query(requirement)]
    bare = (requirement.skill or "").strip()
    for candidate in (bare, f"{bare} {requirement.category}".strip()):
        if candidate and all(candidate.lower() != v.lower() for v in variants):
            variants.append(candidate)
    return variants


def retrieve_for_requirements(
    requirements: list[Requirement],
    *,
    user_id: int,
    analysis_id: int,
    collection: str,
    document_ids: list[int],
    all_chunks: list[dict] | None = None,
    top_k: int = 6,
    similarity_threshold: float = 0.15,
    app=None,
) -> dict[str, list[EvidenceHit]]:
    """Return ``{requirement_key: [EvidenceHit, ...]}``."""
    chunks = all_chunks if all_chunks is not None else load_analysis_chunks(analysis_id, user_id, app=app)
    out: dict[str, list[EvidenceHit]] = {}
    for req in requirements:
        semantic = _semantic_hits(
            req, user_id=user_id, collection=collection,
            document_ids=document_ids, top_k=top_k,
            similarity_threshold=similarity_threshold, app=app,
        )
        keyword = _keyword_hits(req, chunks)
        out[req.key()] = _merge_hits(semantic, keyword, limit=top_k)
    return out


def _semantic_hits(requirement: Requirement, *, user_id: int, collection: str,
                   document_ids: list[int], top_k: int, similarity_threshold: float,
                   app=None) -> list[EvidenceHit]:
    from flask import current_app

    from app.rag.config import get_rag_config

    app = app or current_app
    merged: dict[str, EvidenceHit] = {}
    for query in query_variants(requirement):
        try:
            result = retrieve(
                query,
                user_id=user_id,
                collection=collection,
                document_ids=document_ids,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                config=get_rag_config(app),
                store_collection=app.config.get("KNOWLEDGE_GAP_COLLECTION_NAME", "interview_knowledge_gap"),
            )
        except Exception as e:  # noqa: BLE001 - retrieval failure must not invent evidence
            logger.warning("Gap semantic retrieval failed for %s: %s", requirement.skill, e)
            continue
        for item in result.get("results") or []:
            meta = item.get("metadata") or {}
            hit = EvidenceHit(
                text=(item.get("text") or "").strip(),
                document_id=_as_int(meta.get("document_id")),
                document_name=str(meta.get("document_name") or "Document"),
                document_type=str(meta.get("document_type") or ""),
                page_number=_as_int(meta.get("page_number")),
                section=(str(meta.get("section")) if meta.get("section") else None),
                similarity=float(item.get("similarity") or 0.0),
                match_type="semantic",
                chunk_id=item.get("chunk_id"),
            )
            if not hit.text:
                continue
            key = _text_key(hit.text)
            existing = merged.get(key)
            if existing is None or hit.similarity > existing.similarity:
                merged[key] = hit
    return sorted(merged.values(), key=lambda h: h.similarity, reverse=True)[:top_k]


def _keyword_hits(requirement: Requirement, chunks: list[dict]) -> list[EvidenceHit]:
    aliases = _keyword_aliases(requirement)
    if not aliases or not chunks:
        return []
    hits: list[EvidenceHit] = []
    for chunk in chunks:
        text = (chunk.get("text") or "").strip()
        if not text or not contains_alias(text, aliases):
            continue
        meta = chunk.get("metadata") or {}
        section = str(meta.get("section")) if meta.get("section") else None
        occurrences = sum(len(re.findall(re.escape(a), text, re.I)) for a in aliases if a)
        score = 0.55 + min(occurrences, 3) * 0.04
        if (section or "").lower() in _STRONG_SECTIONS:
            score += 0.1
        hits.append(EvidenceHit(
            text=text,
            document_id=_as_int(meta.get("document_id")),
            document_name=str(meta.get("document_name") or "Document"),
            document_type=str(meta.get("document_type") or ""),
            page_number=_as_int(meta.get("page_number")),
            section=section,
            similarity=min(round(score, 3), 0.85),
            match_type="keyword",
            chunk_id=chunk.get("chunk_id"),
        ))
    return hits


def _keyword_aliases(requirement: Requirement) -> list[str]:
    if requirement.kind in {"skill", "soft"}:
        return aliases_for_skill(requirement.skill)
    if requirement.kind == "experience":
        return ["years of experience", "years experience", "work experience", "internship"]
    if requirement.kind == "education":
        return ["bachelor", "master", "b.tech", "m.tech", "bca", "mca", "degree", "university"]
    return [requirement.skill.lower()]


def _merge_hits(semantic: list[EvidenceHit], keyword: list[EvidenceHit], *, limit: int) -> list[EvidenceHit]:
    merged: dict[str, EvidenceHit] = {}
    for hit in [*keyword, *semantic]:
        key = _text_key(hit.text)
        existing = merged.get(key)
        if existing is None:
            merged[key] = hit
            continue
        if hit.match_type != existing.match_type:
            existing.match_type = "hybrid"
        if hit.similarity > existing.similarity:
            existing.similarity = hit.similarity
    ordered = sorted(merged.values(), key=lambda h: h.similarity, reverse=True)
    return ordered[:limit]


def _text_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())[:400]


def _as_int(value):
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
