"""Role-aware analysis of the selected job description (JD).

The selected job description is the **primary source of truth** for interview
question generation.  This module turns a saved ``JobDescription`` (plus the
candidate-selected role) into a compact, structured *role profile* that is
injected into every AI prompt, and provides a scalable **job-family
classification** used to pick relevant interview categories.

Design rules:

* NOTHING is invented.  Every skill / technology / responsibility emitted is
  backed by literal evidence in the job title, the raw JD text, or an existing
  ``JobRequirement`` row.  Missing pieces are simply omitted.
* Questions are NOT hardcoded here.  We only choose *which categories* are
  relevant per job family; the LLM still writes original questions.  This is
  the "scalable role-aware approach" — one classification table instead of
  hardcoded question lists per job title.
* Job-family detection is ordered most-specific-first so e.g. "Machine
  Learning Engineer" is not swallowed by the generic software-engineering
  match, and "Frontend Developer" is not treated as generic backend.
"""
from __future__ import annotations

import re
from typing import Iterable

# ---------------------------------------------------------------------------
# Job families
# ---------------------------------------------------------------------------

FAMILY_SOFTWARE_ENGINEER = "software_engineering"
FAMILY_PYTHON_DEVELOPER = "python_developer"
FAMILY_BACKEND = "backend_developer"
FAMILY_FRONTEND = "frontend_developer"
FAMILY_FULLSTACK = "fullstack_developer"
FAMILY_MOBILE = "mobile_developer"
FAMILY_DATA_ANALYST = "data_analyst"
FAMILY_DATA_SCIENTIST = "data_scientist"
FAMILY_ML_ENGINEER = "machine_learning_engineer"
FAMILY_DATA_ENGINEER = "data_engineer"
FAMILY_DEVOPS = "devops_engineer"
FAMILY_SRE = "site_reliability_engineer"
FAMILY_QA = "qa_engineer"
FAMILY_PRODUCT_MANAGER = "product_manager"
FAMILY_UI_UX = "ui_ux_designer"
FAMILY_OTHER = "other"

FAMILY_LABELS = {
    FAMILY_SOFTWARE_ENGINEER: "Software Engineer",
    FAMILY_PYTHON_DEVELOPER: "Python Developer",
    FAMILY_BACKEND: "Backend Developer",
    FAMILY_FRONTEND: "Frontend Developer",
    FAMILY_FULLSTACK: "Full Stack Developer",
    FAMILY_MOBILE: "Mobile Developer",
    FAMILY_DATA_ANALYST: "Data Analyst",
    FAMILY_DATA_SCIENTIST: "Data Scientist",
    FAMILY_ML_ENGINEER: "Machine Learning Engineer",
    FAMILY_DATA_ENGINEER: "Data Engineer",
    FAMILY_DEVOPS: "DevOps Engineer",
    FAMILY_SRE: "Site Reliability Engineer",
    FAMILY_QA: "QA / Test Engineer",
    FAMILY_PRODUCT_MANAGER: "Product Manager",
    FAMILY_UI_UX: "UI/UX Designer",
    FAMILY_OTHER: "Other",
}

# Job families where programming questions / coding problems / DSA are
# appropriate (subject to what the JD actually asks for).
PROGRAMMING_FAMILIES = {
    FAMILY_SOFTWARE_ENGINEER, FAMILY_PYTHON_DEVELOPER, FAMILY_BACKEND,
    FAMILY_FRONTEND, FAMILY_FULLSTACK, FAMILY_MOBILE, FAMILY_ML_ENGINEER,
    FAMILY_DATA_ENGINEER, FAMILY_DATA_SCIENTIST, FAMILY_QA, FAMILY_DEVOPS,
    FAMILY_SRE,
}
# Families where classic DSA / LeetCode-style questions are central.
CS_CORE_FAMILIES = {
    FAMILY_SOFTWARE_ENGINEER, FAMILY_PYTHON_DEVELOPER, FAMILY_BACKEND,
    FAMILY_FULLSTACK, FAMILY_MOBILE, FAMILY_FRONTEND, FAMILY_QA,
}

# Ordered: first match wins.  (family, regexes over title+body)
_FAMILY_MATCHERS: list[tuple[str, list[str]]] = [
    (FAMILY_ML_ENGINEER, [
        r"machine\s*learning", r"\bml\s+engineer", r"\bmlops\b",
        r"\bai\s+engineer", r"deep\s*learning", r"\bnlp\s+engineer",
    ]),
    (FAMILY_DATA_SCIENTIST, [
        r"data\s*scientist", r"data\s*science", r"research\s*scientist",
    ]),
    (FAMILY_DATA_ENGINEER, [
        r"data\s*engineer", r"\betl\b", r"data\s*pipeline", r"analytics\s*engineer",
    ]),
    (FAMILY_DATA_ANALYST, [
        r"data\s*analyst", r"business\s*analyst", r"analytics",
        r"\bbi\s+analyst", r"reporting\s*analyst",
    ]),
    (FAMILY_UI_UX, [
        r"\bui/ux\b", r"\bux\s*designer", r"\bui\s*designer",
        r"user\s*experience", r"product\s*designer", r"interaction\s*designer",
    ]),
    (FAMILY_DEVOPS, [
        r"\bdevops\b", r"\bdev\s*ops\b", r"cloud\s*engineer",
        r"platform\s*engineer", r"infrastructure\s*engineer",
    ]),
    (FAMILY_SRE, [
        r"site\s*reliability", r"\bsre\b",
    ]),
    (FAMILY_QA, [
        r"\bqa\b", r"quality\s*assurance", r"test\s*engineer",
        r"software\s*tester", r"\bsdet\b", r"automation\s*tester",
    ]),
    (FAMILY_PRODUCT_MANAGER, [
        r"product\s*manager", r"\bproduct\s*owner\b", r"technical\s*program\s*manager",
    ]),
    (FAMILY_MOBILE, [
        r"mobile\s*(developer|engineer)", r"\bios\s*(developer|engineer)",
        r"\bandroid\s*(developer|engineer)", r"react\s*native", r"\bflutter\b",
    ]),
    (FAMILY_FULLSTACK, [
        r"full[\s-]*stack", r"fullstack",
    ]),
    (FAMILY_FRONTEND, [
        r"front[\s-]*end", r"\bui\s*(developer|engineer)",
        r"web\s*developer", r"react\s*developer", r"angular\s*developer",
        r"vue\s*developer",
    ]),
    (FAMILY_BACKEND, [
        r"back[\s-]*end", r"server[\s-]*side",
        r"api\s*(developer|engineer)", r"\bnode\.?js\s*developer",
        r"java\s*backend", r"golang\s*developer", r"\bgo\s+developer",
        r"\.net\s*developer", r"php\s*developer", r"ruby\s*(on\s*rails)?\s*developer",
    ]),
    (FAMILY_PYTHON_DEVELOPER, [
        r"python\s*(developer|engineer)", r"\bdjango\s*(developer|engineer)",
        r"\bflask\s*(developer|engineer)", r"\bfastapi\s*(developer|engineer)",
    ]),
    (FAMILY_SOFTWARE_ENGINEER, [
        r"software\s*(engineer|developer)", r"\bswe\b", r"\bsde\b",
        r"\bprogrammer\b", r"software\s*development",
        r"java\s*(developer|engineer)", r"c\+\+\s*(developer|engineer)",
        r"c#\s*(developer|engineer)", r"\.net\s*(developer|engineer)",
        r"software\s*engineering",
    ]),
]

# ---------------------------------------------------------------------------
# Relevant interview topics per job family (guidance, NOT hardcoded questions)
# ---------------------------------------------------------------------------
DSA_TOPICS = [
    "arrays", "strings", "linked lists", "stacks", "queues",
    "hash maps / hash sets", "binary trees", "binary search trees", "graphs",
    "recursion and backtracking", "sorting algorithms", "searching algorithms",
    "greedy algorithms", "dynamic programming", "two pointers",
    "sliding window", "binary search", "heaps / priority queues",
]

CORE_CS_TOPICS = [
    "object-oriented programming", "SOLID principles", "database fundamentals",
    "SQL queries", "operating systems", "computer networks",
    "APIs and REST", "exception handling", "debugging",
    "software development lifecycle", "testing fundamentals",
]

_FAMILY_TOPIC_POOLS: dict[str, list[str]] = {
    FAMILY_SOFTWARE_ENGINEER: DSA_TOPICS + CORE_CS_TOPICS,
    FAMILY_PYTHON_DEVELOPER: (
        DSA_TOPICS + CORE_CS_TOPICS
        + ["Python language fundamentals", "Python standard library",
           "memory management", "concurrency", "virtual environments",
           "Python testing (pytest)"]
    ),
    FAMILY_BACKEND: (
        ["APIs and REST", "database design", "SQL and query optimization",
         "authentication and authorization", "backend architecture", "caching",
         "error handling", "system design according to experience level",
         "message queues", "concurrency", "security"]
        + DSA_TOPICS[:8]
    ),
    FAMILY_FRONTEND: [
        "HTML and CSS", "JavaScript", "frameworks required by the job",
        "DOM", "browser fundamentals", "component architecture",
        "state management", "API integration", "frontend coding tasks",
        "accessibility", "performance", "responsive design", "testing",
    ],
    FAMILY_FULLSTACK: [
        "JavaScript/TypeScript", "required backend language", "HTML and CSS",
        "required frameworks", "databases and SQL", "APIs and REST",
        "authentication", "frontend-backend integration", "deployment",
        "system design according to experience level",
    ] + DSA_TOPICS[:6],
    FAMILY_MOBILE: [
        "required mobile framework (React Native / Flutter / iOS / Android)",
        "app architecture", "state management", "navigation",
        "networking / API integration", "local storage", "performance",
        "platform conventions", "testing", "app lifecycle",
    ],
    FAMILY_DATA_ANALYST: [
        "SQL queries and joins", "window functions", "aggregations",
        "Python and Pandas", "NumPy", "Excel", "Power BI and Tableau when required",
        "statistics and probability", "data cleaning", "exploratory data analysis",
        "data visualization", "business case studies", "analytical problem-solving",
        "A/B testing basics",
    ],
    FAMILY_DATA_SCIENTIST: [
        "Python", "NumPy and Pandas", "statistics and probability",
        "machine learning algorithms", "model evaluation", "feature engineering",
        "data cleaning", "exploratory data analysis", "experimentation",
        "SQL", "data visualization", "model deployment when relevant",
    ],
    FAMILY_ML_ENGINEER: [
        "Python", "NumPy and Pandas", "machine learning algorithms",
        "model evaluation", "feature engineering", "statistics",
        "deep learning", "neural networks", "TensorFlow or PyTorch when required",
        "NLP when relevant", "model deployment", "ML pipelines", "SQL when relevant",
    ],
    FAMILY_DATA_ENGINEER: [
        "SQL", "data pipelines / ETL", "required pipeline frameworks",
        "data warehousing", "databases", "data modeling", "Spark when required",
        "orchestration (Airflow etc.) when required", "cloud storage",
        "data quality", "Python", "streaming when relevant",
    ],
    FAMILY_DEVOPS: [
        "Linux", "Git", "Docker", "Kubernetes when relevant", "CI/CD",
        "cloud services", "networking", "monitoring", "infrastructure as code",
        "shell scripting", "security basics",
    ],
    FAMILY_SRE: [
        "Linux", "observability / monitoring", "incident response",
        "networking", "cloud services", "automation", "CI/CD", "reliability engineering",
    ],
    FAMILY_QA: [
        "testing fundamentals", "test design", "automation testing",
        "required test frameworks", "API testing", "regression testing",
        "SQL for test data", "bug triage", "CI/CD integration",
    ],
    FAMILY_PRODUCT_MANAGER: [
        "product strategy", "roadmapping", "user research",
        "prioritization frameworks", "metrics and analytics",
        "stakeholder communication", "case studies", "agile",
    ],
    FAMILY_UI_UX: [
        "design principles", "user research", "wireframing", "prototyping",
        "Figma", "design systems", "usability testing", "accessibility",
        "design case studies", "information architecture",
    ],
    FAMILY_OTHER: [],
}


def classify_role_family(*texts: str) -> str:
    """Classify into a job family using title first, then body text."""
    ordered = [t for t in texts if t]
    title = (ordered[0] if ordered else "").lower()
    body = " ".join(ordered[1:]).lower()
    # Title match takes precedence over incidental body mentions.
    for scope in (title, body):
        if not scope:
            continue
        for family, patterns in _FAMILY_MATCHERS:
            for pat in patterns:
                if re.search(pat, scope):
                    return family
    return FAMILY_OTHER


def is_programming_family(family: str) -> bool:
    return family in PROGRAMMING_FAMILIES


def is_cs_core_family(family: str) -> bool:
    return family in CS_CORE_FAMILIES


def relevant_topics(family: str) -> list[str]:
    return list(_FAMILY_TOPIC_POOLS.get(family, []))


# ---------------------------------------------------------------------------
# Required vs preferred skill extraction from raw JD text (nothing invented)
# ---------------------------------------------------------------------------
_REQUIRED_HEADING_RE = re.compile(
    r"(?i)^\s*(?:#{1,6}\s*)?[\s>*\-\u2022]*"
    r"(required|requirements|must[\s-]*have|qualifications|what you'?ll need"
    r"|what you will need|what we require|key requirements|essential|minimum qualifications"
    r"|required skills|required technical skills|required qualifications"
    r"|you (?:must|should) have|we are looking for"
    r"|core requirements|mandatory)\b.*$"
)
_PREFERRED_HEADING_RE = re.compile(
    r"(?i)^\s*(?:#{1,6}\s*)?[\s>*\-\u2022]*"
    r"(preferred|nice[\s-]*to[\s-]*have|bonus|plus|advantage|a plus"
    r"|preferred skills|preferred qualifications|good to have"
    r"|it'?s a plus|not required|optional|desired)\b.*$"
)
_RESPONSIBILITY_HEADING_RE = re.compile(
    r"(?i)^\s*(?:#{1,6}\s*)?[\s>*\-\u2022]*"
    r"(responsibilities|key responsibilities|what you'?ll do|what you will do"
    r"|duties|role|job duties|you will|primary responsibilities"
    r"|what this role does|day[\s-]*to[\s-]*day)\b.*$"
)
_OTHER_HEADING_RE = re.compile(
    r"(?im)^\s*(?:#{1,6}\s+|[A-Z][A-Za-z0-9 &'/-]{1,60}:)\s*$"
    r"|^\s*(?:#{1,6}\s+).*$"
)
_BULLET_RE = re.compile(r"^\s*(?:[-*\u2022\u2013]|\d+[.)])\s+(.+?)\s*$")

_DEPARTMENT_RE = re.compile(
    r"(?im)^\s*(?:department|team|group|org|organization|organisation"
    r"|job\s*category|category|division|function)\s*[:\-\u2013\u2014]\s*(.+?)\s*$"
)
_EXPERIENCE_RE = re.compile(r"(\d+\+?\s*(?:years?|yrs?)[^.\n;]{0,80})", re.I)


def split_jd_sections(raw_text: str) -> dict[str, str]:
    """Split raw JD text into ``required`` / ``preferred`` / ``responsibilities`` / ``other``."""
    required_lines: list[str] = []
    preferred_lines: list[str] = []
    responsibility_lines: list[str] = []
    other_lines: list[str] = []
    current = "other"
    for line in (raw_text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _PREFERRED_HEADING_RE.match(stripped):
            current = "preferred"
            continue
        if _REQUIRED_HEADING_RE.match(stripped):
            current = "required"
            continue
        if _RESPONSIBILITY_HEADING_RE.match(stripped):
            current = "responsibilities"
            continue
        if _OTHER_HEADING_RE.match(stripped):
            current = "other"
            continue
        target = {
            "required": required_lines, "preferred": preferred_lines,
            "responsibilities": responsibility_lines, "other": other_lines,
        }[current]
        target.append(stripped)
    return {
        "required": "\n".join(required_lines),
        "preferred": "\n".join(preferred_lines),
        "responsibilities": "\n".join(responsibility_lines),
        "other": "\n".join(other_lines),
    }


def _bullets(text: str, limit: int = 20) -> list[str]:
    items: list[str] = []
    for line in (text or "").splitlines():
        m = _BULLET_RE.match(line.strip())
        if m:
            items.append(m.group(1).strip()[:300])
        elif line.strip() and len(items) < limit:
            # prose lines inside a section count too (short ones)
            if len(line.strip()) <= 300:
                items.append(line.strip())
    # de-dup preserving order
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out[:limit]


def extract_skills_safe(text: str) -> list[str]:
    """Extract technical skills with literal evidence; never invent."""
    try:
        from app.services.skill_extraction import extract_skills
        return extract_skills(text or "")
    except Exception:  # noqa: BLE001 - extraction must never break prompting
        return []


def _merge_unique(primary: Iterable[str], extra: Iterable[str], limit: int = 40) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in list(primary) + list(extra):
        item = (item or "").strip()
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            out.append(item)
    return out[:limit]


def extract_jd_skills(
    raw_text: str,
    requirement_texts: Iterable[str] = (),
) -> dict[str, list[str]]:
    """Return ``{required, preferred, technologies, responsibilities}`` from a JD.

    Skills are extracted from the relevant *section* first, then merged with
    any ``JobRequirement`` rows.  Nothing is invented: every emitted skill is
    backed by literal text.
    """
    sections = split_jd_sections(raw_text)
    required_text = sections["required"] + "\n" + "\n".join(requirement_texts or [])
    required = extract_skills_safe(required_text)
    preferred = extract_skills_safe(sections["preferred"])
    technologies = extract_skills_safe((raw_text or ""))
    responsibilities = _bullets(sections["responsibilities"])
    # A skill that appears in preferred section shouldn't be duplicated as required.
    preferred_keys = {p.lower() for p in preferred}
    required = [r for r in required if r.lower() not in preferred_keys]
    return {
        "required": required,
        "preferred": preferred,
        "technologies": technologies,
        "responsibilities": responsibilities,
    }


def extract_experience_requirements(raw_text: str, requirement_texts: Iterable[str] = ()) -> list[str]:
    """Return experience requirements literally present in the JD."""
    out: list[str] = []
    blob = (raw_text or "") + "\n" + "\n".join(requirement_texts or [])
    for match in _EXPERIENCE_RE.findall(blob):
        text = match.strip()[:200]
        if text.lower() not in {o.lower() for o in out}:
            out.append(text)
    return out[:5]


def extract_department(raw_text: str) -> str:
    """Return a department/team/category ONLY if explicitly labelled; else ''."""
    match = _DEPARTMENT_RE.search(raw_text or "")
    return match.group(1).strip()[:120] if match else ""


def render_role_profile(profile: dict) -> str:
    """Render a compact human-readable role profile for prompt injection."""
    lines: list[str] = []
    family = profile.get("role_family") or FAMILY_OTHER
    label = FAMILY_LABELS.get(family, "Other")
    lines.append(f"Job family: {label}")
    if profile.get("effective_role"):
        lines.append(f"Job title: {profile['effective_role']}")
    if profile.get("jd_department"):
        lines.append(f"Department/team: {profile['jd_department']}")
    if profile.get("is_programming_role"):
        lines.append("Programming-focused role: coding problems, DSA and language-specific questions are appropriate when the JD requires them.")
    else:
        lines.append("Non-programming role: do NOT force DSA or coding questions; prioritise the competencies in the JD.")
    if profile.get("jd_required_skills"):
        lines.append("Required skills from JD: " + ", ".join(profile["jd_required_skills"]))
    if profile.get("jd_preferred_skills"):
        lines.append("Preferred skills from JD: " + ", ".join(profile["jd_preferred_skills"]))
    if profile.get("jd_technologies"):
        lines.append("Technologies/frameworks mentioned in JD: " + ", ".join(profile["jd_technologies"]))
    if profile.get("jd_experience"):
        lines.append("Experience requirements from JD: " + "; ".join(profile["jd_experience"]))
    if profile.get("jd_responsibilities"):
        lines.append("Key responsibilities from JD:")
        for r in profile["jd_responsibilities"][:12]:
            lines.append(f"  - {r}")
    topics = relevant_topics(family)
    if topics:
        lines.append("Typical relevant interview topics for this job family (only if supported by the JD): " + ", ".join(topics))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Intelligent question distribution (scalable, not a rigid hardcoded list)
# ---------------------------------------------------------------------------
# Slot pools per job family. These name *categories*, never concrete
# questions. The plan adapts to category filter, JD skills and count.

_PROGRAMMING_TECH_SLOTS = [
    "DSA conceptual question on arrays/strings",
    "LeetCode-style coding problem (Easy)",
    "DSA conceptual question on linked lists/stacks/queues",
    "LeetCode-style coding problem (Medium)",
    "DSA conceptual question on trees/graphs/hashing/recursion",
    "Algorithm analysis: time and space complexity",
    "LeetCode-style coding problem (two pointers/sliding window/binary search)",
    "Core programming / object-oriented programming (per JD language)",
    "DSA conceptual question on sorting/searching/greedy/dynamic programming",
    "Database / SQL / relevant JD core engineering topic",
    "LeetCode-style coding problem (Medium/Hard per difficulty)",
    "APIs / REST / exception handling / debugging / testing (per JD)",
]

_FAMILY_SLOT_POOLS: dict[str, list[str]] = {
    FAMILY_SOFTWARE_ENGINEER: _PROGRAMMING_TECH_SLOTS,
    FAMILY_PYTHON_DEVELOPER: (
        _PROGRAMMING_TECH_SLOTS + ["Python language fundamentals specific to the JD"]
    ),
    FAMILY_BACKEND: (
        ["API design and REST", "Database design", "SQL query / optimization",
         "Authentication and authorization", "Caching", "Error handling",
         "Backend architecture", "System design (per experience level)",
         "Required backend language question"]
        + _PROGRAMMING_TECH_SLOTS[:5]
    ),
    FAMILY_FRONTEND: [
        "HTML/CSS question", "JavaScript question",
        "Question on a framework required by the job description", "DOM / browser fundamentals",
        "Component architecture", "State management", "API integration",
        "Frontend coding task", "Accessibility / performance / responsive design",
        "Testing",
    ],
    FAMILY_FULLSTACK: [
        "JavaScript/TypeScript", "Required backend language", "HTML/CSS",
        "Required framework", "Database / SQL", "API design",
        "Authentication", "Frontend-backend integration", "Deployment",
        "System design (per experience level)",
    ],
    FAMILY_MOBILE: [
        "Required mobile framework question", "App architecture", "State management",
        "Navigation", "Networking / API integration", "Local storage",
        "Performance", "Platform conventions", "Testing",
    ],
    FAMILY_DATA_ANALYST: [
        "SQL query / joins question", "SQL aggregation / window functions",
        "Python Pandas / NumPy question", "Statistics and probability",
        "Data cleaning / exploratory data analysis", "Data visualization",
        "Question on a data-visualization/BI tool required by the job description (if any)", "Excel",
        "Business case study", "Analytical problem-solving",
    ],
    FAMILY_DATA_SCIENTIST: [
        "Statistics / probability", "Machine learning algorithm question",
        "Model evaluation", "Feature engineering", "Python NumPy/Pandas",
        "SQL", "Exploratory data analysis / data cleaning",
        "Experimentation / A/B testing", "Model deployment when relevant",
        "Case study",
    ],
    FAMILY_ML_ENGINEER: [
        "Machine learning algorithm question", "Model evaluation",
        "Feature engineering", "Statistics", "Python NumPy/Pandas",
        "Deep learning / neural networks", "Question on a required ML framework named in the job description",
        "NLP when relevant", "ML pipeline / deployment", "SQL when relevant",
    ],
    FAMILY_DATA_ENGINEER: [
        "SQL question", "Data pipeline / ETL question", "Required pipeline framework",
        "Data warehousing / data modeling", "Python", "Data quality",
        "Orchestration when required", "Cloud storage", "Streaming when relevant",
    ],
    FAMILY_DEVOPS: [
        "Linux question", "Git question", "Docker question",
        "Kubernetes when relevant", "CI/CD", "Cloud services", "Networking",
        "Monitoring", "Infrastructure as code", "Shell scripting",
    ],
    FAMILY_SRE: [
        "Linux", "Observability / monitoring", "Incident response",
        "Networking", "Reliability engineering", "Automation", "CI/CD",
    ],
    FAMILY_QA: [
        "Testing fundamentals", "Test design", "Automation testing",
        "Required test framework", "API testing", "SQL for test data",
        "Bug triage", "Regression testing",
    ],
    FAMILY_PRODUCT_MANAGER: [
        "Product strategy", "Roadmapping", "Prioritization framework",
        "Metrics / analytics", "User research", "Stakeholder communication",
        "Case study", "Agile",
    ],
    FAMILY_UI_UX: [
        "Design principles", "User research", "Wireframing", "Prototyping",
        "Design tool required by the job", "Design systems", "Usability testing", "Accessibility",
        "Design case study", "Information architecture",
    ],
    FAMILY_OTHER: [],
}

_BEHAVIORAL_SLOT = "Behavioral question relevant to this job"
_HR_SLOT = "HR / motivation question relevant to this job"


def _jd_adjusted_slots(base: list[str], jd_skills: Iterable[str]) -> list[str]:
    """Ensure JD-named technologies appear; never add unrelated ones.

    JD-specific slots are woven toward the front so they aren't pushed out
    by round-robin truncation for short interviews.
    """
    skills = [s.strip() for s in (jd_skills or []) if s and s.strip()]
    extra = [f"JD-specific question on required skill: {s}" for s in skills[:4]]
    out = list(base)
    if not extra:
        return out
    # insert JD-specific slots at positions 3,5,... (after core slots start)
    merged: list[str] = []
    ei = 0
    for i, slot in enumerate(out):
        merged.append(slot)
        if ei < len(extra) and i in (1, 3, 5, 7):
            merged.append(extra[ei]); ei += 1
    while ei < len(extra):
        merged.append(extra[ei]); ei += 1
    return merged


def build_question_plan(
    family: str,
    *,
    category: str = "technical",
    num_questions: int = 5,
    jd_skills: Iterable[str] = (),
) -> list[str]:
    """Return a list of *category* slots of length >= num_questions.

    Scalable role-aware distribution. For programming families in a
    technical/mixed track, DSA + coding + complexity + core-engineering
    slots are balanced. Non-programming families use their own pools.
    Behavioral/HR tracks get only behavioral/HR slots.
    """
    n = max(1, int(num_questions or 1))
    cat = (category or "technical").lower()
    if cat == "behavioral":
        return [_BEHAVIORAL_SLOT] * n
    if cat == "hr":
        return [_HR_SLOT] * n

    if is_programming_family(family):
        base = _FAMILY_SLOT_POOLS.get(family) or _PROGRAMMING_TECH_SLOTS
    else:
        base = _FAMILY_SLOT_POOLS.get(family) or []
    base = _jd_adjusted_slots(base, jd_skills)

    if cat == "mixed" and base:
        # interleave a behavioral slot roughly every 3rd question
        out = []
        for i in range(n):
            if i % 3 == 2:
                out.append(_BEHAVIORAL_SLOT)
            else:
                out.append(base[i % len(base)] if base else _BEHAVIORAL_SLOT)
        return out

    if not base:
        base = ["JD-relevant question for this role"]
    # weighted round-robin over the pool
    plan = [base[i % len(base)] for i in range(n)]
    return plan


def question_focus_for(
    family: str,
    index: int,
    *,
    category: str = "technical",
    num_questions: int = 5,
    jd_skills: Iterable[str] = (),
) -> str:
    """Return the suggested category for question number *index* (0-based)."""
    plan = build_question_plan(family, category=category, num_questions=max(num_questions, index + 1), jd_skills=jd_skills)
    if not plan:
        return ""
    return plan[index % len(plan)]
