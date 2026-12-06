"""Basic resume text extraction + heuristic field parsing.

Uses pypdf for text extraction and regex heuristics. Does NOT claim AI
parsing. All parsing happens in ``extract_basic_facts``; callers do not
need to know which library or regular expression produced each field.

Technical-skill extraction lives in ``app.services.skill_extraction`` and is
re-exported here for backward compatibility. It is NOT a tiny hardcoded
substring match anymore.
"""
import hashlib
import re

from app.services.skill_extraction import extract_skills  # noqa: F401

COMMON_SKILLS = [
    "python", "java", "c++", "c#", "javascript", "typescript", "go", "rust",
    "sql", "mysql", "postgresql", "mongodb", "redis", "flask", "django",
    "fastapi", "react", "angular", "vue", "node", "docker", "kubernetes",
    "aws", "azure", "gcp", "git", "linux", "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "machine learning", "deep learning", "nlp",
    "html", "css", "rest", "graphql", "celery", "rabbitmq", "kafka",
    "excel", "tableau", "power bi", "spark", "hadoop", "airflow",
]

EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_RE = re.compile(r"(\+?\d[\d\s\-().]{7,}\d)")


def checksum_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_text_from_pdf(path: str) -> str:
    """Extract full text from a PDF without silently discarding content.

    Uses pypdf. Tries layout-preserving extraction (keeps columns / tables /
    spacing where possible) and falls back to plain extraction; whichever
    yields more textual content wins per page. Nothing extracted is stripped
    during cleaning; horizontal/vertical whitespace is normalised downstream
    by ``app.nlp.preprocessing.clean_text``. Per-page failures are skipped,
    not fatal. Scanned/image-only PDFs return "" (caller reports OCR may be
    required); no OCR is performed here.
    """
    from pypdf import PdfReader

    reader = PdfReader(path)
    parts = []
    for page in reader.pages:
        plain = ""
        layout = ""
        try:
            plain = page.extract_text() or ""
        except Exception:
            plain = ""
        try:
            layout = page.extract_text(extraction_mode="layout") or ""
        except Exception:
            layout = ""
        # Prefer whichever extraction retained more actual content.
        chosen = layout if _text_richness(layout) >= _text_richness(plain) else plain
        parts.append(chosen)
    return "\n".join(parts).strip()


def _text_richness(text: str) -> int:
    """Crude measure of extracted content (alphanumeric characters)."""
    return sum(1 for ch in (text or "") if ch.isalnum())


def is_insufficient_text(text: str, *, min_chars: int = 16, min_words: int = 3) -> bool:
    """True when a PDF produced little/no text -> likely scanned/image-only."""
    t = (text or "").strip()
    if len(t) < min_chars:
        return True
    words = re.findall(r"[A-Za-z0-9]{2,}", t)
    return len(words) < min_words


def extract_basic_facts(text: str) -> dict:
    """Return dict of field_key -> value using heuristics only."""
    email_m = EMAIL_RE.search(text or "")
    phone_m = PHONE_RE.search(text or "")
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    name = lines[0] if lines else ""
    if len(name) > 80 or "@" in name:
        name = ""
    # Technical skills: broad, case-insensitive, word-boundary extraction across
    # the FULL text with section/context awareness and alias handling. Returns
    # canonical/original names, deduplicated. NOT a tiny hardcoded substring scan.
    skills = extract_skills(text or "")
    # naive education / experience slices: first matching lines
    education = ""
    for ln in lines:
        if re.search(r"b\.?tech|m\.?tech|bachelor|master|bca|mca|b\.sc|m\.sc|mba|ph\.?d|college|university|degree", ln, re.I):
            education = ln[:500]
            break
    experience = ""
    for ln in lines:
        if re.search(r"experience|worked|developer|engineer|analyst|intern|years", ln, re.I):
            experience = ln[:500]
            break
    return {
        "name": name[:120],
        "email": email_m.group(0) if email_m else "",
        "phone": phone_m.group(0).strip()[:40] if phone_m else "",
        "skills": ", ".join(skills),
        "education": education,
        "experience": experience,
    }
