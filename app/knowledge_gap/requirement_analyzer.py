"""Dynamic job-requirement extraction for the Knowledge Gap Detector.

The job description is analysed, not matched against a fixed list of expected
skills:

1. The NVIDIA-backed LLM (when configured) extracts concrete requirements and
   groups them into logical categories. This is the primary path.
2. A deterministic NLP fallback always runs: it reads the actual JD sections
   (required vs preferred), extracts technical terms from the text (using the
   shared skill registry only for *normalisation*, never as the source of
   truth), detects soft skills, experience and education requirements, and
   fills any requirement the LLM missed.

Nothing is hardcoded as an analysis result; the registry is a vocabulary used
to canonicalise names such as ``sklearn`` -> ``Scikit-learn``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.knowledge_gap.llm import ai_configured, llm_json
from app.knowledge_gap.preprocessing import (
    clean_document_text,
    keyword_terms,
    normalize_skill,
)
from app.models.knowledge_gap import IMPORTANCE_PREFERRED, IMPORTANCE_REQUIRED
from app.services.skill_extraction import extract_skills

ALLOWED_CATEGORIES = [
    "Programming",
    "Machine Learning",
    "Deep Learning",
    "Generative AI",
    "Backend",
    "Frontend",
    "Databases",
    "Data Engineering",
    "Cloud & DevOps",
    "Tools",
    "Soft Skills",
    "Experience",
    "Education",
    "Other",
]
_CATEGORY_ORDER = {c: i for i, c in enumerate(ALLOWED_CATEGORIES)}

_CATEGORY_SETS = {
    "Programming": {
        "python", "java", "c", "c++", "c#", "javascript", "typescript", "php", "r",
        "sql", "ruby", "go", "rust", "swift", "kotlin", "scala", "perl", "bash",
        "shell", "powershell", "matlab", "objective-c", "dart", "lua", "haskell",
        "elixir", "clojure", "groovy", "julia", "f#", "vba", "assembly", "solidity",
    },
    "Machine Learning": {
        "machine learning", "scikit-learn", "pandas", "numpy", "xgboost", "lightgbm",
        "catboost", "random forest", "svm", "naive bayes", "k-means", "clustering",
        "classification", "regression", "logistic regression", "linear regression",
        "decision trees", "reinforcement learning", "computer vision", "opencv",
        "yolo", "spacy", "gensim", "nltk", "exploratory data analysis",
        "data visualization", "statistics",
    },
    "Deep Learning": {
        "deep learning", "tensorflow", "keras", "pytorch", "cnn", "rnn", "lstm", "gru",
        "transformers", "bert", "gpt", "ann", "neural networks", "attention",
    },
    "Generative AI": {
        "generative ai", "llm", "rag", "retrieval-augmented generation", "embeddings",
        "vector databases", "chromadb", "pinecone", "weaviate", "faiss", "milvus",
        "qdrant", "langchain", "llamaindex", "prompt engineering", "langgraph",
        "autogen", "crewai", "hugging face", "fine-tuning",
    },
    "Backend": {
        "flask", "django", "fastapi", "spring", "spring boot", "laravel",
        "ruby on rails", "asp.net", ".net", "nestjs", "express.js", "node.js",
        "node", "rest apis", "rest api", "rest", "soap", "graphql", "grpc",
        "websockets", "microservices", "celery", "rabbitmq", "kafka", "api design",
    },
    "Frontend": {
        "html", "css", "scss", "sass", "less", "bootstrap", "tailwind css", "react",
        "react.js", "react native", "angular", "vue.js", "svelte", "next.js",
        "nuxt.js", "redux", "jquery", "vite", "webpack", "gatsby", "electron",
    },
    "Databases": {
        "mysql", "postgresql", "mongodb", "sqlite", "firebase", "redis", "cassandra",
        "dynamodb", "oracle", "sql server", "mariadb", "neo4j", "elasticsearch",
        "couchdb", "firestore", "sqlalchemy", "database design", "pl/sql", "t-sql",
    },
    "Data Engineering": {
        "apache spark", "hadoop", "hive", "airflow", "etl", "dbt", "snowflake",
        "bigquery", "redshift", "kafka", "data pipelines", "data warehousing",
        "power bi", "tableau", "looker", "excel", "sas", "spss",
    },
    "Cloud & DevOps": {
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "jenkins",
        "ci/cd", "github actions", "terraform", "ansible", "prometheus", "grafana",
        "nginx", "apache", "linux", "unix", "heroku", "vercel", "netlify", "devops",
        "cloud", "microservices",
    },
    "Tools": {
        "git", "github", "gitlab", "bitbucket", "vs code", "visual studio",
        "jupyter notebook", "google colab", "postman", "npm", "yarn", "pip",
        "cmake", "maven", "gradle", "agile", "scrum", "kanban", "jira", "confluence",
    },
}
_CANONICAL_CATEGORY = {
    skill: category for category, skills in _CATEGORY_SETS.items() for skill in skills
}

_SOFT_SKILLS = [
    "communication", "teamwork", "collaboration", "leadership", "problem solving",
    "critical thinking", "analytical thinking", "ownership", "adaptability",
    "mentoring", "stakeholder management", "time management", "presentation",
    "written communication", "attention to detail", "creativity", "negotiation",
    "conflict resolution", "decision making", "project management",
]

_PREFERRED_MARKERS = re.compile(
    r"\b(?:preferred|nice to have|bonus|plus|good to have|desirable|advantage)\b", re.I
)
_REQUIRED_MARKERS = re.compile(
    r"\b(?:required|requirements|must have|must-have|minimum qualifications|qualifications)\b", re.I
)
_EXPERIENCE_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b", re.I)
_DEGREE_RE = re.compile(
    r"\b(?:bachelor(?:'s)?|master(?:'s)?|b\.?tech|m\.?tech|bca|mca|b\.?sc|m\.?sc|mba|ph\.?d|degree)\b[^.\n]{0,80}",
    re.I,
)
_ROLE_RE = re.compile(r"(?im)^\s*(?:job\s*title|role|position)\s*[:\-]\s*(.+)$")
_TECH_SIGNAL_RE = re.compile(r"[+#./]|\d|[a-z][A-Z]|\b[A-Z]{2,}\b")


@dataclass
class Requirement:
    skill: str
    category: str = "Other"
    importance: str = IMPORTANCE_REQUIRED
    kind: str = "skill"
    why_it_matters: str = ""
    expected_evidence: str = ""
    source: str = "deterministic"
    context: str = ""

    def key(self) -> str:
        return normalize_skill(self.skill).casefold()


def categorize_skill(skill: str, context: str = "") -> str:
    """Assign a logical category from the skill name (taxonomy, not results)."""
    key = (skill or "").strip().lower()
    if key in _CANONICAL_CATEGORY:
        return _CANONICAL_CATEGORY[key]
    canonical = (normalize_skill(skill) or "").lower()
    if canonical in _CANONICAL_CATEGORY:
        return _CANONICAL_CATEGORY[canonical]
    ctx = (context or "").lower()
    if re.search(r"\b(?:database|sql|storage|schema)\b", ctx):
        return "Databases"
    if re.search(r"\b(?:cloud|docker|kubernetes|deploy|infrastructure|devops)\b", ctx):
        return "Cloud & DevOps"
    if re.search(r"\b(?:machine learning|model|classifier|dataset)\b", ctx):
        return "Machine Learning"
    if re.search(r"\b(?:neural|deep learning|transformer|cnn|embedding)\b", ctx):
        return "Deep Learning"
    if re.search(r"\b(?:llm|rag|retrieval|generative|prompt)\b", ctx):
        return "Generative AI"
    if re.search(r"\b(?:api|backend|server|endpoint|web service)\b", ctx):
        return "Backend"
    if re.search(r"\b(?:frontend|ui|react|css|html)\b", ctx):
        return "Frontend"
    return "Other"


def detect_role_title(jd_text: str) -> str:
    match = _ROLE_RE.search(jd_text or "")
    if match:
        return match.group(1).strip()[:255]
    first = next((ln.strip() for ln in (jd_text or "").splitlines() if ln.strip()), "")
    if first and len(first) <= 120 and not first.endswith("."):
        return first[:255]
    return ""


def analyze_requirements(jd_text: str, *, role_title: str = "", ai_service=None,
                         max_requirements: int = 30) -> tuple[str, list[Requirement]]:
    """Return ``(role_title, requirements)`` for the job description."""
    text = clean_document_text(jd_text or "")
    if not text.strip():
        return role_title or "", []
    detected_role = role_title.strip() or detect_role_title(text)
    requirements: list[Requirement] = []
    if ai_configured(ai_service):
        requirements.extend(_llm_requirements(ai_service, text, detected_role))
    requirements.extend(_deterministic_requirements(text))
    merged = _merge(requirements)
    merged.sort(key=lambda r: (
        0 if r.importance == IMPORTANCE_REQUIRED else 1,
        _CATEGORY_ORDER.get(r.category, len(ALLOWED_CATEGORIES)),
        r.skill.casefold(),
    ))
    return detected_role, merged[:max(1, max_requirements)]


# ---------------------------------------------------------------------------
# LLM extraction
# ---------------------------------------------------------------------------
def _llm_requirements(ai_service, jd_text: str, role_title: str) -> list[Requirement]:
    payload = llm_json(ai_service, "gap.requirement_extraction", {
        "role_title": role_title or "(not provided)",
        "job_description": jd_text[:12000],
        "categories": ", ".join(ALLOWED_CATEGORIES),
    }, temperature=0.1, max_tokens=2200)
    if not payload:
        return []
    items = payload.get("requirements")
    if not isinstance(items, list):
        return []
    out: list[Requirement] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        skill = normalize_skill(str(item.get("skill") or ""))
        if not skill or len(skill) > 120:
            continue
        category = str(item.get("category") or "").strip()
        if category not in ALLOWED_CATEGORIES:
            category = categorize_skill(skill, str(item.get("why_it_matters") or ""))
        importance = str(item.get("importance") or "").strip().lower()
        if importance not in {IMPORTANCE_REQUIRED, IMPORTANCE_PREFERRED}:
            importance = IMPORTANCE_REQUIRED
        kind = str(item.get("kind") or "skill").strip().lower()
        if kind not in {"skill", "soft", "experience", "education"}:
            kind = "skill"
        out.append(Requirement(
            skill=skill,
            category=category,
            importance=importance,
            kind=kind,
            why_it_matters=str(item.get("why_it_matters") or "").strip()[:1000],
            expected_evidence=str(item.get("expected_evidence") or "").strip()[:1000],
            source="llm",
        ))
    return out


# ---------------------------------------------------------------------------
# Deterministic extraction (offline fallback + gap filling)
# ---------------------------------------------------------------------------
def _deterministic_requirements(jd_text: str) -> list[Requirement]:
    out: list[Requirement] = []
    preferred_context = False
    seen: set[str] = set()

    for raw_line in jd_text.splitlines():
        line = raw_line.strip(" \t-*•–—")
        if not line:
            continue
        if _PREFERRED_MARKERS.search(line) and len(line) < 120:
            preferred_context = True
        elif _REQUIRED_MARKERS.search(line) and len(line) < 120:
            preferred_context = False
        importance = IMPORTANCE_PREFERRED if preferred_context else IMPORTANCE_REQUIRED

        # Technical skills (registry canonicalisation over the literal line).
        for skill in extract_skills(line):
            key = normalize_skill(skill).casefold()
            if key in seen:
                continue
            seen.add(key)
            out.append(Requirement(
                skill=normalize_skill(skill),
                category=categorize_skill(skill, line),
                importance=importance,
                kind="skill",
                context=line[:500],
                why_it_matters=_why_from_context(skill, line, importance),
            ))

        # Soft skills.
        low = line.lower()
        for soft in _SOFT_SKILLS:
            if soft in low and f"soft:{soft}" not in seen:
                seen.add(f"soft:{soft}")
                out.append(Requirement(
                    skill=soft.title(),
                    category="Soft Skills",
                    importance=importance,
                    kind="soft",
                    context=line[:500],
                    why_it_matters=_why_from_context(soft, line, importance),
                ))

        # Unknown technical tokens on bullet-like requirement lines.
        if re.match(r"^.{0,4}(?:[A-Z][A-Za-z0-9+#./\-]{1,30})$", line) or ":" in line:
            for token in keyword_terms(line):
                if not _looks_technical(token) or token.lower() in seen:
                    continue
                seen.add(token.lower())
                out.append(Requirement(
                    skill=normalize_skill(token),
                    category=categorize_skill(token, line),
                    importance=importance,
                    kind="skill",
                    context=line[:500],
                    why_it_matters=_why_from_context(token, line, importance),
                ))

    # Experience.
    years = [int(m.group(1)) for m in _EXPERIENCE_RE.finditer(jd_text)]
    if years:
        n = max(years)
        out.append(Requirement(
            skill=f"{n}+ years of professional experience",
            category="Experience",
            importance=IMPORTANCE_REQUIRED,
            kind="experience",
            context=f"{n}+ years",
            why_it_matters=f"The job description asks for at least {n} years of professional experience.",
        ))

    # Education.
    degree = _DEGREE_RE.search(jd_text)
    if degree:
        text = re.sub(r"\s+", " ", degree.group(0)).strip()
        out.append(Requirement(
            skill=text[:120],
            category="Education",
            importance=IMPORTANCE_REQUIRED,
            kind="education",
            context=text,
            why_it_matters="The job description states an education requirement.",
        ))
    return out


def _looks_technical(token: str) -> bool:
    t = (token or "").strip()
    if len(t) < 2 or len(t) > 40:
        return False
    if not re.search(r"[A-Za-z]", t):
        return False
    if t.lower() in {"and", "the", "with", "for", "you", "will", "our", "team"}:
        return False
    return bool(_TECH_SIGNAL_RE.search(t))


def _why_from_context(skill: str, line: str, importance: str) -> str:
    snippet = re.sub(r"\s+", " ", line).strip()[:220]
    label = "required" if importance == IMPORTANCE_REQUIRED else "preferred"
    return f"Listed as {label} in the job description: “{snippet}”"


_GENERIC_SUFFIXES = {
    "systems", "system", "development", "engineering", "programming",
    "technologies", "technology", "frameworks", "framework", "libraries",
    "library", "tools", "tool", "skills", "skill",
}


def _merge_key(skill: str) -> str:
    """Conservative duplicate key: strips a parenthetical or a generic suffix.

    ``Classification (ML)`` merges with ``Classification`` and ``RAG Systems``
    with ``RAG``, while genuinely different skills (``React`` vs ``React
    Native``, ``Machine Learning`` vs ``Deep Learning``) stay separate.
    """
    key = normalize_skill(skill).casefold()
    key = re.sub(r"\s*\([^)]*\)\s*$", "", key).strip()
    words = key.split()
    while len(words) > 1 and words[-1] in _GENERIC_SUFFIXES:
        words.pop()
    return " ".join(words)


def _merge(requirements: list[Requirement]) -> list[Requirement]:
    merged: dict[str, Requirement] = {}
    for req in requirements:
        key = _merge_key(req.skill)
        if not key:
            continue
        current = merged.get(key)
        if current is None:
            merged[key] = req
            continue
        if req.importance == IMPORTANCE_REQUIRED:
            current.importance = IMPORTANCE_REQUIRED
        if not current.why_it_matters and req.why_it_matters:
            current.why_it_matters = req.why_it_matters
        if not current.expected_evidence and req.expected_evidence:
            current.expected_evidence = req.expected_evidence
        if current.source != "llm" and req.source == "llm":
            current.source = "llm"
    return list(merged.values())
