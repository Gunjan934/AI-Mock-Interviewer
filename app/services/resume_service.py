"""Basic resume text extraction + heuristic field parsing.

Uses pypdf for text extraction and regex heuristics. Does NOT claim AI
parsing. All parsing happens in ``extract_basic_facts``; callers do not
need to know which library or regular expression produced each field.
"""
import hashlib
import re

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
    from pypdf import PdfReader

    reader = PdfReader(path)
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(parts).strip()


def extract_basic_facts(text: str) -> dict:
    """Return dict of field_key -> value using heuristics only."""
    email_m = EMAIL_RE.search(text or "")
    phone_m = PHONE_RE.search(text or "")
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    name = lines[0] if lines else ""
    if len(name) > 80 or "@" in name:
        name = ""
    lowered = (text or "").lower()
    skills = sorted({s for s in COMMON_SKILLS if s in lowered})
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
