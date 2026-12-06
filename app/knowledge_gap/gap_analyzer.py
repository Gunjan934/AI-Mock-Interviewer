"""Evidence-based skill classification and readiness scoring.

The status of every requirement is derived from retrieved evidence, never
from assumptions:

* **Strong evidence** - a direct technology mention with supportive semantic
  similarity, or a highly similar passage in an experience/project section.
* **Partial evidence** - the skill is mentioned, but the context is thin
  (e.g. only a skills list) or the semantic match is moderate.
* **Needs verification** - only related passages were found; the documents do
  not explicitly demonstrate the skill.
* **Not demonstrated** - nothing relevant was found in the available
  documents. This deliberately does NOT mean the candidate lacks the skill;
  the UI says it is "not demonstrated in the available documents" and invites
  additional evidence.

When the LLM is configured it refines the human-readable explanation fields
(and may adjust a status within the evidence-backed bounds). It can never mark
a skill as strong when no evidence was retrieved.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from app.knowledge_gap.evidence_retriever import EvidenceHit
from app.knowledge_gap.llm import ai_configured, llm_json
from app.knowledge_gap.preprocessing import aliases_for_skill, contains_alias
from app.knowledge_gap.requirement_analyzer import Requirement
from app.models.knowledge_gap import (
    IMPORTANCE_REQUIRED,
    SKILL_STATUSES,
    STATUS_LABELS,
    STATUS_NEEDS_VERIFICATION,
    STATUS_NOT_DEMONSTRATED,
    STATUS_PARTIAL,
    STATUS_STRONG,
)

_STRONG_SECTIONS = {"experience", "projects", "achievements", "implementation", "responsibilities"}
_STATUS_SCORE = {
    STATUS_STRONG: 1.0,
    STATUS_PARTIAL: 0.55,
    STATUS_NEEDS_VERIFICATION: 0.3,
    STATUS_NOT_DEMONSTRATED: 0.0,
}


@dataclass
class SkillAssessment:
    requirement: Requirement
    status: str
    score: float
    evidence: list[EvidenceHit] = field(default_factory=list)
    evidence_summary: str = ""
    gap_reason: str = ""
    why_it_matters: str = ""
    learn_recommendation: str = ""

    @property
    def skill(self) -> str:
        return self.requirement.skill

    @property
    def label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)


def assess_skills(
    requirements: list[Requirement],
    evidence_map: dict[str, list[EvidenceHit]],
    *,
    ai_service=None,
    role_title: str = "",
    jd_text: str = "",
) -> list[SkillAssessment]:
    assessments = [_assess_one(req, evidence_map.get(req.key(), []), role_title=role_title) for req in requirements]
    if ai_configured(ai_service) and assessments:
        _llm_refine(ai_service, assessments, role_title=role_title, jd_text=jd_text)
    return assessments


def readiness_score(assessments: list[SkillAssessment]) -> float:
    """Weighted 0-100 estimate from evidence statuses (not a hiring probability)."""
    weighted = 0.0
    total = 0.0
    for a in assessments:
        weight = 1.0 if a.requirement.importance == IMPORTANCE_REQUIRED else 0.5
        weighted += weight * _STATUS_SCORE.get(a.status, 0.0)
        total += weight
    if total <= 0:
        return 0.0
    return round(100.0 * weighted / total, 1)


def status_counts(assessments: list[SkillAssessment]) -> dict[str, int]:
    counts = {status: 0 for status in SKILL_STATUSES}
    for a in assessments:
        counts[a.status] = counts.get(a.status, 0) + 1
    return counts


def priority_learning_areas(assessments: list[SkillAssessment], limit: int = 5) -> list[SkillAssessment]:
    gaps = [a for a in assessments if a.status != STATUS_STRONG]
    gaps.sort(key=lambda a: (
        0 if a.requirement.importance == IMPORTANCE_REQUIRED else 1,
        _STATUS_SCORE.get(a.status, 0.0),
        a.skill.casefold(),
    ))
    return gaps[:limit]


# ---------------------------------------------------------------------------
# Deterministic classification
# ---------------------------------------------------------------------------
def _assess_one(req: Requirement, hits: list[EvidenceHit], *, role_title: str) -> SkillAssessment:
    hits = sorted(hits, key=lambda h: h.similarity, reverse=True)
    max_sim = max((h.similarity for h in hits), default=0.0)
    has_keyword = any(h.match_type in {"keyword", "hybrid"} for h in hits)
    strong_section = any((h.section or "").lower() in _STRONG_SECTIONS for h in hits)
    direct = any(_direct_mention(req, h.text) for h in hits)

    if not hits:
        status = STATUS_NOT_DEMONSTRATED
    elif max_sim >= 0.62 or (has_keyword and direct and (max_sim >= 0.45 or strong_section)):
        status = STATUS_STRONG
    elif has_keyword or max_sim >= 0.40:
        status = STATUS_PARTIAL
    elif max_sim >= 0.28:
        status = STATUS_NEEDS_VERIFICATION
    else:
        status = STATUS_NOT_DEMONSTRATED

    evidence_summary = _evidence_summary(req, hits, status)
    gap_reason = _gap_reason(req, status, max_sim)
    why = req.why_it_matters or _default_why(req, role_title)
    learn = _learn_recommendation(req, status)
    return SkillAssessment(
        requirement=req, status=status, score=_STATUS_SCORE.get(status, 0.0),
        evidence=hits, evidence_summary=evidence_summary, gap_reason=gap_reason,
        why_it_matters=why, learn_recommendation=learn,
    )


def _direct_mention(req: Requirement, text: str) -> bool:
    if req.kind in {"skill", "soft"}:
        return contains_alias(text, aliases_for_skill(req.skill))
    return bool(re.search(r"(?:years?|degree|bachelor|master|internship|university)", text or "", re.I))


def _evidence_summary(req: Requirement, hits: list[EvidenceHit], status: str) -> str:
    if not hits:
        return f"No mention of {req.skill} was found in the uploaded documents."
    parts = []
    for hit in hits[:3]:
        location = hit.document_name
        if hit.page_number:
            location += f", page {hit.page_number}"
        if hit.section:
            location += f" ({hit.section})"
        snippet = re.sub(r"\s+", " ", hit.text).strip()[:260]
        parts.append(f"{location}: “{snippet}”")
    prefix = {
        STATUS_STRONG: "Direct supporting evidence found.",
        STATUS_PARTIAL: "The documents mention this area, but depth is not clearly demonstrated.",
        STATUS_NEEDS_VERIFICATION: "Only related passages were found; the skill is not explicitly demonstrated.",
        STATUS_NOT_DEMONSTRATED: "No supporting evidence found.",
    }.get(status, "")
    return f"{prefix} " + " ".join(parts)


def _gap_reason(req: Requirement, status: str, max_sim: float) -> str:
    if status == STATUS_STRONG:
        return f"{req.skill} is demonstrated by the retrieved evidence."
    if status == STATUS_PARTIAL:
        return (
            f"{req.skill} appears in the documents, but the evidence is thin "
            f"(similarity {max_sim:.2f}). The job description asks for practical depth that is not clearly shown."
        )
    if status == STATUS_NEEDS_VERIFICATION:
        return (
            f"Only related material was found for {req.skill} (similarity {max_sim:.2f}). "
            "There is no explicit example of using it."
        )
    return (
        f"{req.skill} was not found in the available documents. This does not necessarily mean you do not know it - "
        "it is simply not demonstrated by the uploaded material. Add a project report or note as supporting evidence "
        "if you have used it."
    )


def _default_why(req: Requirement, role_title: str) -> str:
    role = role_title or "the target role"
    if req.importance == IMPORTANCE_REQUIRED:
        return f"The job description lists {req.skill} as a required capability for {role}."
    return f"The job description lists {req.skill} as a preferred capability for {role}."


def _learn_recommendation(req: Requirement, status: str) -> str:
    if status == STATUS_STRONG:
        return f"Keep {req.skill} fresh: be ready to explain trade-offs and a concrete project."
    if status == STATUS_PARTIAL:
        return f"Deepen {req.skill}: build one small concrete example and be ready to explain design decisions."
    if status == STATUS_NEEDS_VERIFICATION:
        return f"Make {req.skill} explicit: prepare a concrete example, its outcome and the concepts behind it."
    return f"Learn the fundamentals of {req.skill}, then apply them in a small project you can discuss."


# ---------------------------------------------------------------------------
# LLM refinement (bounded by retrieved evidence)
# ---------------------------------------------------------------------------
def _llm_refine(ai_service, assessments: list[SkillAssessment], *, role_title: str, jd_text: str) -> None:
    by_key = {a.requirement.key(): a for a in assessments}
    for start in range(0, len(assessments), 6):
        batch = assessments[start:start + 6]
        payload = llm_json(ai_service, "gap.evidence_analysis", {
            "role_title": role_title or "(not provided)",
            "job_description_excerpt": (jd_text or "")[:2500],
            "items": json.dumps(_items_context(batch), ensure_ascii=False),
        }, temperature=0.1, max_tokens=2200)
        if not payload:
            continue
        items = payload.get("assessments")
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            from app.knowledge_gap.preprocessing import normalize_skill

            key = normalize_skill(str(item.get("skill") or "")).casefold()
            assessment = by_key.get(key)
            if assessment is None:
                continue
            has_evidence = bool(assessment.evidence)
            status = str(item.get("status") or "").strip().lower()
            if status in SKILL_STATUSES and has_evidence:
                assessment.status = status
                assessment.score = _STATUS_SCORE.get(status, assessment.score)
            elif not has_evidence:
                assessment.status = STATUS_NOT_DEMONSTRATED
                assessment.score = 0.0
            for field_name in ("gap_reason", "why_it_matters", "learn_recommendation"):
                value = str(item.get(field_name) or "").strip()
                if value:
                    setattr(assessment, field_name, value[:2000])


def _items_context(batch: list[SkillAssessment]) -> list[dict]:
    out = []
    for a in batch:
        out.append({
            "skill": a.skill,
            "category": a.requirement.category,
            "importance": a.requirement.importance,
            "kind": a.requirement.kind,
            "status": a.status,
            "evidence": [
                {
                    "document": h.document_name,
                    "page": h.page_number,
                    "section": h.section,
                    "similarity": round(float(h.similarity or 0), 3),
                    "text": re.sub(r"\s+", " ", h.text)[:500],
                }
                for h in a.evidence[:4]
            ],
        })
    return out
