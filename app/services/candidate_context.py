"""Candidate + job context assembly for AI question generation (Phase 2).

Builds a bounded, user-scoped context dict from the candidate's own
profile, latest resume facts, and (if it belongs to them) a saved job
description. Missing pieces are omitted, never invented.

**The selected job description is the primary source of truth for question
generation.**  When a saved JD is selected we extract, with literal evidence
only: job title, full description text, required skills, preferred skills,
technologies/frameworks, experience requirements, responsibilities,
department/team, and classify the job *family* so the AI picks relevant
interview categories.  Candidate skills/resume are secondary context (used
e.g. in resume mode to personalise), never a substitute for JD requirements.

All inputs are treated as *untrusted data* — text is collapsed and
truncated so uploaded documents stay small and cannot blow up prompts.
"""
from __future__ import annotations

import re

from app.ai.services.role_analysis import (
    FAMILY_LABELS,
    classify_role_family,
    extract_department,
    extract_experience_requirements,
    extract_jd_skills,
    is_programming_family,
    render_role_profile,
)
from app.models.job_description import JobDescription
from app.models.profile import CandidateProfile
from app.models.resume import Resume

_WS = re.compile(r"\s+")

# Bounds on JD content injected into prompts.
_JD_RAW_LIMIT = 6000
_JD_REQ_LIMIT = 3000
_JD_LIST_LIMIT = 24

_NOT_PROVIDED = "(not provided)"
# No selected JD renders as "(not provided)" (also guards the 'no JD' case).
_NO_JD = _NOT_PROVIDED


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


def _render_jd_requirements(jd_title: str, raw: str, req_lines: list[str],
                            extracted: dict) -> str:
    """Rich, bounded rendering of the selected JD for prompt injection."""
    parts: list[str] = []
    if jd_title:
        parts.append(f"Job title: {jd_title}")
    if extracted.get("required"):
        parts.append("Required skills: " + ", ".join(extracted["required"]))
    if extracted.get("preferred"):
        parts.append("Preferred skills: " + ", ".join(extracted["preferred"]))
    if extracted.get("technologies"):
        parts.append("Technologies/frameworks mentioned: " + ", ".join(extracted["technologies"]))
    if req_lines:
        parts.append("Stated requirements:\n- " + "\n- ".join(req_lines[:40]))
    if extracted.get("responsibilities"):
        parts.append("Responsibilities:\n- " + "\n- ".join(extracted["responsibilities"][:20]))
    if raw:
        parts.append("Full job description text:\n" + raw)
    return "\n\n".join(parts)[: _JD_REQ_LIMIT + _JD_RAW_LIMIT]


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

    # ---- Candidate-owned skills (secondary to JD requirements) ------------
    candidate_skills: list[str] = []
    if profile and profile.skills:
        candidate_skills.extend(_clean(s, 60) for s in profile.skills if _clean(s, 60))
    if resume:
        skills_value = _fact_line(resume, "skills")
        if skills_value:
            candidate_skills.extend(s.strip() for s in skills_value.split(",") if s.strip())
    candidate_skills = sorted({s for s in candidate_skills if s})[:30]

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

    # ---- Selected job description (PRIMARY source of truth) ---------------
    jd_title = ""
    jd_raw = ""
    jd_req_lines: list[str] = []
    jd_department = ""
    if job_description_id:
        jd = JobDescription.query.filter_by(
            id=job_description_id, user_id=user_id
        ).first()  # ownership-scoped: another user's JD is invisible here
        if jd is not None:
            jd_title = _clean(jd.title, 120)
            jd_raw = (jd.raw_text or "").strip()[:_JD_RAW_LIMIT]
            for r in (jd.requirements or []):
                text = _clean(r.text, 300)
                if not text:
                    continue
                kind = (r.kind or "skill").strip().lower()
                jd_req_lines.append(f"[{kind}] {text}")
            jd_department = extract_department(jd.raw_text or "")

    # Skill extraction from the *selected* JD only (literal evidence).
    jd_req_texts = [ln.split("] ", 1)[1] if "] " in ln else ln for ln in jd_req_lines]
    extracted = extract_jd_skills(jd_raw, requirement_texts=jd_req_texts)
    # Explicit `skill`-kind requirement rows are required skills.
    explicit_required = [
        ln.split("] ", 1)[1] for ln in jd_req_lines if ln.startswith("[skill]")
    ]
    explicit_required += [
        ln.split("] ", 1)[1] for ln in jd_req_lines if ln.startswith("[keyword]")
    ]
    jd_required_skills = _dedupe(extracted["required"] + explicit_required)[:_JD_LIST_LIMIT]
    jd_preferred_skills = _dedupe(extracted["preferred"])[:_JD_LIST_LIMIT]
    jd_technologies = _dedupe(extracted["technologies"] + jd_required_skills + jd_preferred_skills)[:_JD_LIST_LIMIT]
    jd_responsibilities = _dedupe(extracted["responsibilities"])[:16]
    jd_experience = _dedupe(
        [ln.split("] ", 1)[1] for ln in jd_req_lines if ln.startswith("[experience]")]
        + extract_experience_requirements(jd_raw, jd_req_texts)
    )[:6]
    jd_education = _dedupe(
        [ln.split("] ", 1)[1] for ln in jd_req_lines if ln.startswith("[education]")]
    )[:4]

    has_jd = bool(jd_title or jd_raw or jd_req_lines)
    effective_role = jd_title or (role or "")

    # ---- Job-family classification (role + JD evidence) -------------------
    role_family = classify_role_family(
        effective_role, role or "", jd_title, jd_raw, " ".join(jd_req_texts)
    )
    is_programming = is_programming_family(role_family)

    profile_dict = {
        "effective_role": effective_role,
        "role_family": role_family,
        "jd_department": jd_department,
        "is_programming_role": is_programming,
        "jd_required_skills": jd_required_skills,
        "jd_preferred_skills": jd_preferred_skills,
        "jd_technologies": jd_technologies,
        "jd_experience": jd_experience,
        "jd_responsibilities": jd_responsibilities,
    }
    role_profile = render_role_profile(profile_dict)

    jd_requirements_rendered = (
        _render_jd_requirements(jd_title, jd_raw, jd_req_texts, extracted)
        if has_jd else _NO_JD
    )

    asked = [_clean(q, 300) for q in (asked_questions or []) if q]
    return {
        # ---- backwards-compatible keys ----
        "role": role or "",
        "category": category or "",
        "difficulty": difficulty or "",
        "skills": ", ".join(candidate_skills) if candidate_skills else _NOT_PROVIDED,
        "experience": experience or _NOT_PROVIDED,
        "resume_summary": resume_summary or _NOT_PROVIDED,
        "jd_requirements": jd_requirements_rendered,
        "jd_title": jd_title,
        "asked_questions": asked,
        # ---- JD-primary keys ----
        "has_jd": has_jd,
        "effective_role": effective_role,
        "jd_raw_text": jd_raw or _NO_JD,
        "jd_description": jd_raw or _NO_JD,
        "jd_required_skills": ", ".join(jd_required_skills) if jd_required_skills else _NOT_PROVIDED,
        "jd_preferred_skills": ", ".join(jd_preferred_skills) if jd_preferred_skills else _NOT_PROVIDED,
        "jd_technologies": ", ".join(jd_technologies) if jd_technologies else _NOT_PROVIDED,
        "jd_responsibilities": "; ".join(jd_responsibilities) if jd_responsibilities else _NOT_PROVIDED,
        "jd_experience": "; ".join(jd_experience) if jd_experience else _NOT_PROVIDED,
        "jd_education": "; ".join(jd_education) if jd_education else _NOT_PROVIDED,
        "jd_department": jd_department,
        "jd_category": jd_department,
        # ---- role awareness ----
        "role_family": role_family,
        "role_family_label": FAMILY_LABELS.get(role_family, "Other"),
        "is_programming_role": is_programming,
        "role_profile": role_profile,
        # list forms (useful for planners)
        "jd_required_skills_list": jd_required_skills,
        "jd_preferred_skills_list": jd_preferred_skills,
        "candidate_skills_list": candidate_skills,
    }


def _dedupe(items, limit: int | None = None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items or []:
        item = (item or "").strip()
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            out.append(item)
    return out[:limit] if limit else out
