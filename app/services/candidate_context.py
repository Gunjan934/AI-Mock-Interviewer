"""Candidate context assembly for AI question generation (Phase 2).

Builds a bounded, user-scoped context dict from the candidate's own
profile, latest resume facts, and (if it belongs to them) a saved job
description. Missing pieces are omitted, never invented.

All inputs are treated as *untrusted data* — text is collapsed and
truncated so uploaded documents stay small and cannot blow up prompts.
"""
from __future__ import annotations

import re

from app.models.job_description import JobDescription
from app.models.profile import CandidateProfile
from app.models.resume import Resume

_WS = re.compile(r"\s+")


def _clean(text: str, limit: int) -> str:
    """Collapse whitespace and truncate to *limit* characters."""
    if not text:
        return ""
    return _WS.sub(" ", str(text)).strip()[:limit]


def _fact_line(resume: Resume, key: str) -> str:
    for fact in resume.facts or []:
        if fact.field_key == key and fact.field_value:
            return _clean(fact.field_value, 400)
    return ""


def build_candidate_context(
    user_id: int,
    *,
    role: str,
    category: str,
    difficulty: str,
    job_description_id: int | None = None,
    asked_questions: list[str] | None = None,
) -> dict:
    """Assemble AI context for *user_id* (other users' data never included)."""
    profile = CandidateProfile.query.filter_by(user_id=user_id).first()
    resume = Resume.query.filter_by(user_id=user_id).order_by(Resume.id.desc()).first()

    skills: list[str] = []
    if profile and profile.skills:
        skills.extend(_clean(s, 60) for s in profile.skills if _clean(s, 60))
    if resume:
        skills_value = _fact_line(resume, "skills")
        if skills_value:
            skills.extend(s.strip() for s in skills_value.split(",") if s.strip())
    skills = sorted({s for s in skills if s})[:30]

    experience_parts: list[str] = []
    if profile:
        if profile.experience_text:
            experience_parts.append(_clean(profile.experience_text, 300))
        elif profile.experience_years:
            experience_parts.append(f"{profile.experience_years:g} years experience")
        if profile.seniority:
            experience_parts.append(f"seniority: {profile.seniority}")
        if profile.education:
            experience_parts.append(f"education: {_clean(profile.education, 200)}")
    experience = "; ".join(experience_parts)

    resume_lines: list[str] = []
    if resume:
        for key in ("skills", "experience", "education", "projects"):
            value = _fact_line(resume, key)
            if value:
                resume_lines.append(f"{key}: {value}")
    resume_summary = "; ".join(resume_lines)[:1500]

    jd_requirements = ""
    jd_title = ""
    if job_description_id:
        jd = JobDescription.query.filter_by(
            id=job_description_id, user_id=user_id
        ).first()  # ownership-scoped: another user's JD is invisible here
        if jd is not None:
            jd_title = _clean(jd.title, 120)
            reqs = [_clean(r.text, 200) for r in (jd.requirements or []) if r.text]
            jd_requirements = "; ".join(reqs)[:1500]
            if not jd_requirements:
                jd_requirements = _clean(jd.raw_text, 1500)

    asked = [_clean(q, 300) for q in (asked_questions or []) if q]
    return {
        "role": role or "",
        "category": category or "",
        "difficulty": difficulty or "",
        "skills": ", ".join(skills) if skills else "(not provided)",
        "experience": experience or "(not provided)",
        "resume_summary": resume_summary or "(not provided)",
        "jd_requirements": jd_requirements or "(not provided)",
        "jd_title": jd_title,
        "asked_questions": asked,
    }
