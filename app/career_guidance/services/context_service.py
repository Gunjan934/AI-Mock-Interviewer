"""User-scoped candidate context for career guidance.

Reuses ``app.services.candidate_context.build_candidate_context`` instead of
reimplementing resume/profile/JD retrieval. Every query is scoped to the
authenticated user's id. Missing data is reported as missing, never invented.
"""
from __future__ import annotations

import re

from app.models.job_description import JobDescription
from app.models.profile import CandidateProfile
from app.models.resume import Resume
from app.services.candidate_context import build_candidate_context

_WS = re.compile(r"\s+")

# Hard ceiling on serialised context sent to the model in a single turn.
CONTEXT_BUDGET = 6000


def _clean(value, limit: int) -> str:
    if value is None:
        return ""
    return _WS.sub(" ", str(value)).strip()[:limit]


def _fact_line(resume, key: str) -> str:
    """First non-empty ResumeFact value for *key*, for this user's resume only."""
    if not resume:
        return ""
    for fact in resume.facts or []:
        if fact.field_key == key and fact.field_value:
            return _clean(fact.field_value, 400)
    return ""


def _experience_years(profile) -> str:
    if not profile or not profile.experience_years:
        return ""
    return f"{profile.experience_years:g} years of professional experience"


def build_chat_context(user_id: int, *, recent_messages: list[dict] | None = None) -> dict:
    """Build a bounded context dict for *user_id* only."""
    profile = CandidateProfile.query.filter_by(user_id=user_id).first()
    resume = Resume.query.filter_by(user_id=user_id).order_by(Resume.id.desc()).first()
    jd = JobDescription.query.filter_by(user_id=user_id).order_by(JobDescription.id.desc()).first()

    base = build_candidate_context(
        user_id,
        role=_clean(profile.preferred_role if profile else "", 120),
        category="career_guidance",
        difficulty="",
        job_description_id=jd.id if jd else None,
    )

    recent: list[dict] = []
    for item in (recent_messages or [])[-8:]:
        role = _clean(item.get("role"), 16)
        content = _clean(item.get("content"), 800)
        if role in ("user", "assistant") and content:
            recent.append({"role": role, "content": content})

    context: dict[str, object] = {
        "full_name": _clean(profile.full_name if profile else "", 120),
        "preferred_role": _clean(profile.preferred_role if profile else "", 120),
        "industry": _clean(profile.industry if profile else "", 120),
        "seniority": _clean(profile.seniority if profile else "", 32),
        "experience_years": _experience_years(profile),
        "education": _clean(profile.education if profile else "", 400),
        "projects": _clean(profile.projects if profile else "", 400),
        "certifications": _clean(profile.certifications if profile else "", 300),
        "languages": _fact_line(resume, "languages") if resume else "",
        "skills": base.get("skills", ""),
        "experience": base.get("experience", ""),
        "resume_summary": base.get("resume_summary", ""),
        "resume_uploaded": bool(resume and resume.raw_text),
        "profile_data_present": bool(profile and (profile.skills or profile.education or profile.experience_text)),
        "jd_title": base.get("jd_title", ""),
        "jd_requirements": base.get("jd_requirements", ""),
        "recent_messages": recent,
    }

    # Keep the prompt bounded: drop the largest optional blocks first.
    def size() -> int:
        return len(str(context))

    while size() > CONTEXT_BUDGET:
        for key in ("resume_summary", "jd_requirements", "projects", "education",
                    "certifications", "languages", "experience_years", "full_name"):
            value = str(context.get(key) or "")
            if len(value) > 120:
                context[key] = value[: len(value) // 2]
                break
        else:
            context["recent_messages"] = context["recent_messages"][:-1]  # type: ignore[index]
            if not context["recent_messages"]:
                break
    return context
