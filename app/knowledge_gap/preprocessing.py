"""NLP preprocessing for the Knowledge Gap Detector.

Kept deliberately lightweight and dependency-free:

* text cleaning reuses the existing RAG/NLP cleaners,
* sentence segmentation is abbreviation-aware (``C++``, ``e.g.``, ``v1.2`` and
  version numbers are not split),
* section detection groups resume text into meaningful sections (skills,
  experience, projects, education, ...),
* skill normalisation reuses the canonical registry from
  :mod:`app.services.skill_extraction` (technical terms are never removed),
* keyword tokenisation keeps technical tokens (``C++``, ``C#``, ``.NET``,
  ``Node.js``) intact.
"""
from __future__ import annotations

import re

from app.rag.text_cleaner import clean_text as _clean_rag_text
from app.services.skill_extraction import known_canonical, skill_aliases

# Canonical resume/JD sections and the heading variants that map to them.
_SECTION_ALIASES = {
    "summary": {"summary", "profile", "objective", "about me", "professional summary"},
    "skills": {
        "skills", "technical skills", "core competencies", "technologies",
        "technical expertise", "tech stack", "technologies used", "tools",
        "programming languages", "frameworks", "libraries", "competencies",
    },
    "experience": {
        "experience", "work experience", "professional experience", "employment",
        "employment history", "work history", "career history",
    },
    "projects": {
        "projects", "personal projects", "academic projects", "project experience",
        "technical projects", "key projects",
    },
    "education": {"education", "academic background", "qualifications"},
    "certifications": {"certifications", "certificates", "licenses"},
    "achievements": {"achievements", "awards", "honors", "accomplishments"},
    "responsibilities": {"responsibilities", "key responsibilities", "duties"},
    "implementation": {"technical implementation", "implementation", "architecture"},
    "publications": {"publications", "research"},
    "contact": {"contact", "contact information", "personal information"},
}
_SECTION_LOOKUP = {
    alias: section for section, aliases in _SECTION_ALIASES.items() for alias in aliases
}

_ABBREVIATIONS = {
    "e.g.", "i.e.", "etc.", "vs.", "mr.", "mrs.", "ms.", "dr.", "prof.", "inc.",
    "ltd.", "co.", "jr.", "sr.", "no.", "fig.", "approx.", "dept.", "univ.",
}
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "you", "your", "we", "our", "this", "these", "those", "they",
    "their", "can", "should", "must", "may", "not", "no", "all", "any", "each",
    "other", "such", "using", "used", "use", "work", "working", "role", "job",
    "team", "teams", "company", "candidate", "experience", "years", "year",
    "required", "requirements", "preferred", "responsibilities", "ability",
    "strong", "good", "excellent", "plus", "etc", "e.g", "i.e",
}


def clean_document_text(text: str) -> str:
    """Clean text without destroying technical tokens or line structure."""
    return _clean_rag_text(text or "")


def normalize_skill(name: str) -> str:
    """Return the canonical display name when known, else a tidy original."""
    raw = re.sub(r"\s+", " ", (name or "").strip(" \t-*•,;"))
    if not raw:
        return ""
    return known_canonical(raw) or raw


_GENERIC_SKILL_WORDS = {
    "programming", "development", "developer", "engineering", "engineer",
    "experience", "skills", "skill", "basics", "basic", "fundamentals",
    "concepts", "concept", "frameworks", "framework", "libraries", "library",
    "language", "languages", "technologies", "technology", "tools", "tool",
    "modeling", "modelling", "analysis", "systems", "system",
}


def _known_core(name: str) -> str | None:
    """Find the known skill inside a compound requirement name.

    ``Python Programming`` -> ``Python``; ``Machine Learning Basics`` ->
    ``Machine Learning``. Used for alias expansion only, so a compound name
    still matches the plain technology in a resume.
    """
    canonical = known_canonical(name)
    if canonical:
        return canonical
    words = (name or "").split()
    if not words:
        return None
    for end in range(len(words), 0, -1):
        found = known_canonical(" ".join(words[:end]))
        if found:
            return found
    filtered = [w for w in words if w.lower() not in _GENERIC_SKILL_WORDS]
    if filtered and len(filtered) != len(words):
        return _known_core(" ".join(filtered))
    return None


def aliases_for_skill(name: str) -> list[str]:
    """Return search aliases for a skill (canonical + known aliases).

    Compound names are expanded through their known core so ``Python
    Programming`` also matches ``Python``, ``py`` and the rest of Python's
    registry aliases.
    """
    display = (name or "").strip()
    canonical = normalize_skill(display)
    aliases = {canonical.lower(), display.lower()}
    for target in (canonical, display):
        aliases.update(a.lower() for a in skill_aliases(target))
    core = _known_core(canonical) or _known_core(display)
    if core:
        aliases.add(core.lower())
        aliases.update(a.lower() for a in skill_aliases(core))
    return sorted({a for a in aliases if a}, key=len, reverse=True)


def split_sentences(text: str) -> list[str]:
    """Abbreviation-aware sentence segmentation (newlines are boundaries too)."""
    out: list[str] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = _SENTENCE_SPLIT_RE.split(line)
        merged: list[str] = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if merged and _is_abbreviation_tail(merged[-1]):
                merged[-1] = f"{merged[-1]} {part}"
            else:
                merged.append(part)
        out.extend(p for p in merged if p)
    return out


def _is_abbreviation_tail(sentence: str) -> bool:
    tail = sentence.rsplit(" ", 1)[-1].lower()
    if tail in _ABBREVIATIONS:
        return True
    # single initials / version numbers / short tokens like "C++" or "v1.2"
    if re.fullmatch(r"(?:[a-z]\.|[a-z]\d*\.|\d+\.)", tail):
        return True
    return False


def detect_section(line: str) -> str | None:
    """Return the canonical section for a heading line, or None."""
    stripped = (line or "").strip().rstrip(":")
    if not stripped or len(stripped) > 64:
        return None
    low = stripped.lower()
    if low in _SECTION_LOOKUP:
        return _SECTION_LOOKUP[low]
    return None


def split_sections(text: str, default_section: str | None = None) -> list[tuple[str | None, str]]:
    """Split text into ``(section, body)`` blocks using heading lines."""
    blocks: list[tuple[str | None, list[str]]] = []
    current_section = default_section
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        body = "\n".join(buffer).strip()
        if body:
            blocks.append((current_section, body.splitlines()))
        buffer = []

    for line in (text or "").splitlines():
        section = detect_section(line)
        if section:
            flush()
            current_section = section
            continue
        buffer.append(line)
    flush()
    if not blocks and (text or "").strip():
        return [(default_section, (text or "").strip())]
    return [(section, "\n".join(lines).strip()) for section, lines in blocks if "\n".join(lines).strip()]


_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#./_\-]*")


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Tokenise while preserving technical tokens (``C++``, ``Node.js``)."""
    tokens = _TOKEN_RE.findall(text or "")
    if remove_stopwords:
        tokens = [t for t in tokens if t.lower() not in STOPWORDS]
    return tokens


def keyword_terms(text: str) -> list[str]:
    """Unique content tokens in discovery order (for JD sentence scoring)."""
    seen: set[str] = set()
    out: list[str] = []
    for token in tokenize(text):
        key = token.lower()
        if key not in seen:
            seen.add(key)
            out.append(token)
    return out


def contains_alias(text: str, aliases: list[str]) -> bool:
    """Word-boundary alias search that keeps ``C`` != ``C++`` semantics.

    Single-letter aliases (``C``, ``R``) are matched case-sensitively, exactly
    like the shared skill registry, so the English article "a" or a stray "c"
    never counts as the C language.
    """
    haystack = text or ""
    for alias in aliases:
        if not alias:
            continue
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(alias) + r"(?![A-Za-z0-9_])"
        flags = 0 if len(alias) == 1 else re.IGNORECASE
        if re.search(pattern, haystack, flags=flags):
            return True
    return False
