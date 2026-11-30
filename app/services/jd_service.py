"""Basic JD requirement extraction + profile comparison (60% scope).

Rule-based: detects known skills/tech, experience, education mentions.
Comparison is lexical against profile/resume skills — not semantic.
"""
import re

from app.models.job_description import (
    MATCH_EVIDENCED,
    MATCH_NOT,
    MATCH_PARTIAL,
    MATCH_UNCLEAR,
)

SKILL_VOCAB = [
    "python", "java", "sql", "flask", "django", "fastapi", "react",
    "javascript", "typescript", "node", "aws", "azure", "gcp", "docker",
    "kubernetes", "git", "linux", "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "machine learning", "deep learning", "nlp",
    "spark", "hadoop", "tableau", "power bi", "excel", "rest", "graphql",
    "postgresql", "mysql", "mongodb", "redis", "celery", "kafka",
    "c++", "c#", "go", "html", "css",
]


def extract_requirements(jd_text: str) -> list:
    """Return list of dicts: {text, kind}."""
    reqs = []
    lowered = (jd_text or "").lower()
    seen = set()
    for skill in SKILL_VOCAB:
        if skill in lowered and skill not in seen:
            seen.add(skill)
            reqs.append({"text": skill, "kind": "skill"})
    exp_m = re.findall(r"(\d+\+?\s*(?:years?|yrs?)[^.\n]{0,60})", jd_text or "", re.I)
    for e in exp_m[:3]:
        reqs.append({"text": e.strip()[:200], "kind": "experience"})
    edu_m = re.findall(r"((?:bachelor|master|b\.?tech|m\.?tech|bca|mca|degree|mba)[^.\n]{0,80})", jd_text or "", re.I)
    for e in edu_m[:2]:
        reqs.append({"text": e.strip()[:200], "kind": "education"})
    return reqs


def _normalise_skills(skills) -> set:
    if isinstance(skills, str):
        skills = [s.strip().lower() for s in skills.split(",")]
    return {s.strip().lower() for s in (skills or []) if s and s.strip()}


def compare_with_profile(requirements: list, profile_skills, resume_skills_text: str = "") -> list:
    """Classify each requirement. Returns list of {text, kind, match_status, evidence}."""
    have = _normalise_skills(profile_skills) | _normalise_skills(
        [s.strip() for s in (resume_skills_text or "").split(",")]
    )
    out = []
    for r in requirements:
        key = r["text"].strip().lower()
        if not key:
            status, ev = MATCH_UNCLEAR, ""
        elif key in have:
            status, ev = MATCH_EVIDENCED, f"Found '{r['text']}' in profile/resume skills."
        elif any(key in h or h in key for h in have if len(h) > 2):
            status, ev = MATCH_PARTIAL, "Partially related skill found in profile."
        elif r["kind"] in ("experience", "education"):
            status, ev = MATCH_UNCLEAR, "Needs manual review against profile."
        else:
            status, ev = MATCH_NOT, "Not found in profile/resume skills."
        out.append({"text": r["text"], "kind": r["kind"], "match_status": status, "evidence": ev})
    return out


def match_percentage(compared: list) -> float:
    if not compared:
        return 0.0
    score = sum(
        1.0 if c["match_status"] == MATCH_EVIDENCED
        else 0.5 if c["match_status"] == MATCH_PARTIAL else 0.0
        for c in compared
    )
    return round(score / len(compared) * 100.0, 1)


# ---------------------------------------------------------------------------
# Read-only presentation helpers for the Job Management / Job Details UI.
#
# These NEVER mutate the database and NEVER invent data. The job_descriptions
# schema only stores title + raw_text; structured values such as location,
# employment type, or benefits are returned ONLY when they can be read
# conservatively from the saved text itself, otherwise "" / [] is returned so
# the template can hide the section.
# ---------------------------------------------------------------------------

# e.g. "Location: Berlin", "work location - Remote", "LOCATION: New York, NY"
_LOCATION_LABEL_RE = re.compile(
    r"(?im)(?:^|[.;\n][ \t]*)[ \t>*\-\u2022]*(?:work[ \t]+)?\blocation\b[ \t]*[:\-\u2013\u2014][ \t]*([^.;\n]+)"
)
_REMOTE_RE = re.compile(r"\bremote(?:[ \t]+(?:work|first|friendly))?\b", re.I)
_HYBRID_RE = re.compile(r"\bhybrid\b", re.I)
_ONSITE_RE = re.compile(r"\bon[-\s]?site\b|\bin[-\s]office\b", re.I)

# e.g. "Job type: Full-time", "Employment Type - Contract"
_EMPLOYMENT_LABEL_RE = re.compile(
    r"(?im)^[ \t>*\-\u2022]*(?:job[ \t]+type|employment[ \t]+type|work[ \t]+type"
    r"|employment|schedule|type)[ \t]*[:\-\u2013\u2014][ \t]*(.+?)[ \t]*$"
)
# Ordered: more specific phrases first. Canonical output, input matching is case-insensitive.
_EMPLOYMENT_KEYWORDS = [
    ("full-time", "Full-time"),
    ("full time", "Full-time"),
    ("fulltime", "Full-time"),
    ("part-time", "Part-time"),
    ("part time", "Part-time"),
    ("parttime", "Part-time"),
    ("apprenticeship", "Apprenticeship"),
    ("internship", "Internship"),
    ("intern", "Internship"),
    ("contractor", "Contract"),
    ("contract", "Contract"),
    ("freelance", "Freelance"),
    ("temporary", "Temporary"),
    ("permanent", "Permanent"),
]
# Subset safe for scanning free prose (excludes words like "permanent" that
# can appear outside an employment-type statement).
_EMPLOYMENT_SCAN_KEYWORDS = [kw for kw in _EMPLOYMENT_KEYWORDS if kw[0] not in {"permanent"}]

_BENEFITS_HEADING_RE = re.compile(
    r"(?im)^[ \t>*\-\u2022]*(?:benefits?|perks?|what we offer|what's in it for you"
    r"|what you get|compensation and benefits)\s*:?\s*$"
)
_BENEFITS_INLINE_RE = re.compile(
    r"(?im)^[ \t>*\-\u2022]*(?:benefits?|perks?|what we offer)[ \t]*:[ \t]*(.+?)[ \t]*$"
)
_BULLET_RE = re.compile(r"^[ \t]*(?:[-*\u2022\u2013]|\d+[.)])\s+(.+?)\s*$")
_HEADING_RE = re.compile(r"^[ \t]*(?:#{1,6}\s|[A-Z][A-Za-z /&'-]{1,48}:?[ \t]*$)")


def _clean_label_value(value: str, limit: int = 120) -> str:
    """Trim markdown noise / trailing punctuation from a labelled value."""
    value = (value or "").strip().strip("#").strip()
    value = re.sub(r"\s+", " ", value)
    return value.strip(" \t*-•").rstrip(".;,").strip()[:limit]


def extract_location(jd_text: str) -> str:
    """Return a location string ONLY if explicitly present in the saved text.

    Looks for an explicit "Location:" label first, then clear work-arrangement
    keywords (Remote / Hybrid / On-site). Returns "" when nothing is stated.
    """
    text = jd_text or ""
    match = _LOCATION_LABEL_RE.search(text)
    if match:
        cleaned = _clean_label_value(match.group(1))
        if cleaned:
            return cleaned
    if _REMOTE_RE.search(text):
        return "Remote"
    if _HYBRID_RE.search(text):
        return "Hybrid"
    if _ONSITE_RE.search(text):
        return "On-site"
    return ""


def extract_employment_type(jd_text: str) -> str:
    """Return an employment type ONLY if stated in the saved text, else "".

    An explicit "Job type:"/"Employment type:" label wins; otherwise a small
    conservative keyword scan is applied. Nothing is guessed.
    """
    text = jd_text or ""
    match = _EMPLOYMENT_LABEL_RE.search(text)
    if match:
        cleaned = _clean_label_value(match.group(1))
        # A labelled value still has to map to a recognised kind to be trusted.
        lowered = cleaned.lower()
        for needle, canonical in _EMPLOYMENT_KEYWORDS:
            if needle in lowered:
                return canonical
        if lowered in {"remote", "hybrid", "on-site", "onsite"}:
            # e.g. "Job type: Remote" -> location info, not employment kind
            return ""
    lowered = text.lower()
    for needle, canonical in _EMPLOYMENT_SCAN_KEYWORDS:
        if re.search(r"\b" + re.escape(needle) + r"\b", lowered):
            return canonical
    return ""


def extract_benefits(jd_text: str) -> list:
    """Return benefit items ONLY when clearly marked in the saved text.

    Supports "Benefits: a, b, c" on one line, or a Benefits/Perks/What we
    offer heading followed by a bulleted list. Returns [] otherwise.
    Nothing is fabricated; the JobDescription schema has no benefits column.
    """
    text = jd_text or ""
    inline = _BENEFITS_INLINE_RE.search(text)
    if inline:
        value = _clean_label_value(inline.group(1))
        if value:
            # Conservative splitting: semicolons / bullets / newlines only.
            # Commas are left intact (they often occur inside a benefit phrase).
            parts = [p.strip(" \t*-•;") for p in re.split(r"[;\u2022]|\n", value)]
            items = [p for p in parts if p]
            if items:
                return items[:12]
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if _BENEFITS_HEADING_RE.match(line.strip()):
            items = []
            for follow in lines[idx + 1:]:
                stripped = follow.strip()
                if not stripped:
                    if items:
                        break
                    continue
                bullet = _BULLET_RE.match(stripped)
                if bullet:
                    items.append(bullet.group(1).strip())
                elif items:
                    break
                elif _HEADING_RE.match(stripped):
                    break
                else:
                    # non-bullet prose right after heading; stop
                    break
            if items:
                return items[:12]
    return []
