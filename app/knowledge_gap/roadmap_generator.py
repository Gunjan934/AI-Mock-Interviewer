"""Personalised learning roadmap and targeted interview questions.

The roadmap is driven entirely by the identified knowledge gaps: every topic
maps back to a requirement that was not strongly evidenced in the candidate's
documents. The NVIDIA-backed LLM (when configured) writes the detailed
concepts/exercises/questions; a deterministic generator produces grounded
fallbacks from the same gap so the feature still works offline.

No generic roadmap unrelated to the target job is produced: topics that do not
correspond to an identified gap are discarded.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from app.knowledge_gap.gap_analyzer import SkillAssessment
from app.knowledge_gap.llm import ai_configured, llm_json
from app.knowledge_gap.preprocessing import normalize_skill
from app.models.knowledge_gap import (
    IMPORTANCE_REQUIRED,
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    STATUS_NEEDS_VERIFICATION,
    STATUS_NOT_DEMONSTRATED,
    STATUS_PARTIAL,
    STATUS_STRONG,
)

_MAX_TOPICS = 10
_MAX_QUESTIONS = 24

_CATEGORY_CONCEPTS = {
    "Programming": ["language fundamentals", "data structures", "object-oriented design", "complexity analysis", "debugging"],
    "Machine Learning": ["problem framing", "feature preparation", "model selection", "evaluation metrics", "overfitting and validation"],
    "Deep Learning": ["neural network basics", "training loops", "regularisation", "architecture trade-offs", "evaluation"],
    "Generative AI": ["embeddings and vector similarity", "chunking strategies", "retrieval-augmented generation", "hybrid search", "retrieval evaluation", "prompt grounding"],
    "Backend": ["request lifecycle", "REST API design", "validation and error handling", "database integration", "testing"],
    "Frontend": ["component structure", "state management", "accessibility", "responsive layout", "performance"],
    "Databases": ["schema design", "queries and joins", "indexes", "transactions", "query performance"],
    "Data Engineering": ["data pipelines", "batch vs streaming", "data quality", "warehouse modelling", "orchestration"],
    "Cloud & DevOps": ["deployment basics", "containers", "CI/CD", "observability", "infrastructure as code"],
    "Tools": ["daily workflow", "version control", "automation", "collaboration"],
    "Soft Skills": ["structured examples (STAR)", "clear communication", "stakeholder context", "reflection and impact"],
    "Experience": ["project narratives", "ownership and impact", "trade-offs", "measurable outcomes"],
    "Education": ["coursework foundations", "applied projects", "continuous learning"],
    "Other": ["core concepts", "hands-on practice", "common pitfalls", "evaluation"],
}


@dataclass
class RoadmapTopic:
    skill_key: str
    topic: str
    priority: str
    why_it_matters: str
    concepts: list[str] = field(default_factory=list)
    exercise: str = ""
    expected_outcome: str = ""
    related_questions: list[str] = field(default_factory=list)


@dataclass
class GeneratedQuestion:
    skill: str
    question: str
    difficulty: str = "standard"
    rationale: str = ""
    source: str = "template"


def generate_roadmap(
    assessments: list[SkillAssessment],
    *,
    ai_service=None,
    role_title: str = "",
    jd_text: str = "",
) -> tuple[list[RoadmapTopic], list[GeneratedQuestion]]:
    gaps = [a for a in assessments if a.status != STATUS_STRONG]
    topics: list[RoadmapTopic] = []
    questions: list[GeneratedQuestion] = []

    if ai_configured(ai_service) and gaps:
        llm_topics, llm_questions = _llm_generate(ai_service, gaps, role_title=role_title, jd_text=jd_text)
        topics.extend(llm_topics)
        questions.extend(llm_questions)

    covered = {t.skill_key for t in topics}
    for assessment in gaps:
        if assessment.requirement.key() in covered:
            continue
        topic = _fallback_topic(assessment)
        topics.append(topic)
        # More preparation questions for the highest-priority gaps.
        count = {PRIORITY_HIGH: 4, PRIORITY_MEDIUM: 3}.get(topic.priority, 2)
        questions.extend(_fallback_questions(assessment, count=count))

    # Keep only topics backed by a real gap, ordered by priority then importance.
    gap_keys = {a.requirement.key() for a in gaps}
    topics = [t for t in topics if t.skill_key in gap_keys]
    topics.sort(key=lambda t: (
        {PRIORITY_HIGH: 0, PRIORITY_MEDIUM: 1, PRIORITY_LOW: 2}.get(t.priority, 3),
        t.topic.casefold(),
    ))
    topics = topics[:_MAX_TOPICS]
    kept = {t.skill_key for t in topics}
    questions = [q for q in questions if _q_key(q.skill) in kept]
    questions = _dedupe_questions(questions)[:_MAX_QUESTIONS]
    return topics, questions


def priority_for(assessment: SkillAssessment) -> str:
    required = assessment.requirement.importance == IMPORTANCE_REQUIRED
    if required and assessment.status in {STATUS_NOT_DEMONSTRATED, STATUS_NEEDS_VERIFICATION}:
        return PRIORITY_HIGH
    if required or assessment.status in {STATUS_NOT_DEMONSTRATED, STATUS_NEEDS_VERIFICATION}:
        return PRIORITY_MEDIUM
    return PRIORITY_LOW


# ---------------------------------------------------------------------------
# Deterministic fallback
# ---------------------------------------------------------------------------
def _fallback_topic(assessment: SkillAssessment) -> RoadmapTopic:
    skill = assessment.skill
    category = assessment.requirement.category
    concepts = _CATEGORY_CONCEPTS.get(category, _CATEGORY_CONCEPTS["Other"])[:5]
    concepts = [f"{skill}: {c}" for c in concepts] if category != "Soft Skills" else concepts
    return RoadmapTopic(
        skill_key=assessment.requirement.key(),
        topic=skill,
        priority=priority_for(assessment),
        why_it_matters=assessment.why_it_matters or assessment.gap_reason,
        concepts=concepts,
        exercise=(
            f"Build a small, end-to-end example that uses {skill}: define the problem, implement it, "
            "record the result and be ready to explain the trade-offs you chose."
        ),
        expected_outcome=(
            f"You can explain what {skill} is, when to use it, and describe one concrete implementation "
            "with its outcome and limitations."
        ),
        related_questions=[q.question for q in _fallback_questions(assessment, count=3)],
    )


_CATEGORY_QUESTION_TEMPLATES = {
    "Programming": [
        "Explain the difference between common data structures in {skill} and when you would choose each.",
        "How does error/exception handling work in {skill}? Give a concrete example.",
        "Explain an OOP concept in {skill} using an example from one of your projects.",
        "How do you debug and test {skill} code before shipping it?",
    ],
    "Machine Learning": [
        "Explain the difference between classification and regression with an example.",
        "How does cross-validation help you evaluate a model?",
        "Explain precision, recall and F1-score, and when each matters.",
        "How would you handle an imbalanced dataset?",
        "Walk me through how you selected and evaluated the model in your project.",
    ],
    "Deep Learning": [
        "Explain how a neural network learns (forward pass, loss, backpropagation).",
        "What is overfitting in deep learning, and which techniques reduce it?",
        "Compare CNN and transformer architectures for a task you know.",
        "How would you debug a model that is not learning?",
    ],
    "Generative AI": [
        "What is RAG, and why is retrieval useful for an LLM application?",
        "How does semantic retrieval work, and how do embeddings represent documents?",
        "What is the purpose of chunking, and how do you choose chunk size and overlap?",
        "What is the difference between vector search and keyword search? When would you use hybrid retrieval?",
        "How would you evaluate retrieval quality in a RAG system?",
        "How do you reduce hallucinations in a generated answer?",
    ],
    "Backend": [
        "Walk me through the request lifecycle of a {skill} application.",
        "How do you structure a Flask app into routes, models and services?",
        "How do you design a REST endpoint: validation, status codes and error handling?",
        "How do you prevent SQL injection and handle authentication in an API?",
    ],
    "Frontend": [
        "How do you structure the components of a {skill} page?",
        "How do you manage state in a frontend application?",
        "What does accessibility mean in practice for a form or table?",
    ],
    "Databases": [
        "How do you design a schema for a many-to-many relationship?",
        "When does an index speed up a query, and when can it hurt?",
        "Explain transactions and isolation levels in {skill}.",
        "A query is slow in production - how do you diagnose it?",
    ],
    "Data Engineering": [
        "How would you design a data pipeline for a recurring ingestion job?",
        "What is the difference between batch and streaming processing?",
        "How do you ensure data quality in a pipeline?",
    ],
    "Cloud & DevOps": [
        "What is the difference between a container and a virtual machine?",
        "Walk me through deploying a Flask app with {skill}.",
        "How do you monitor a deployed service and detect failures?",
    ],
    "Tools": [
        "How do you use {skill} in your day-to-day workflow?",
        "How do you keep work reviewable with branches, commits and pull requests?",
    ],
    "Soft Skills": [
        "Tell me about a situation where {skill} mattered. What did you do and what was the outcome?",
        "How do you demonstrate {skill} when working with a team under pressure?",
        "Describe feedback you received about {skill} and how you acted on it.",
    ],
}


def _fallback_questions(assessment: SkillAssessment, *, count: int = 2) -> list[GeneratedQuestion]:
    skill = assessment.skill
    category = assessment.requirement.category
    pool = list(_CATEGORY_QUESTION_TEMPLATES.get(category, []))
    pool += [
        f"What is {skill}, and which problem does it solve in a real project?",
        f"Describe a project where you used {skill}. What did you build, and what trade-offs did you make?",
        f"How would you evaluate whether your {skill} solution is correct and effective?",
        f"Which common mistakes do people make with {skill}, and how do you avoid them?",
    ]
    if assessment.requirement.kind == "soft":
        pool = _CATEGORY_QUESTION_TEMPLATES["Soft Skills"] + pool
    if assessment.requirement.kind == "experience":
        pool = [
            "Walk me through your most relevant professional experience and the impact you had.",
            "Which project best demonstrates the experience this role asks for, and why?",
        ] + pool
    if assessment.requirement.kind == "education":
        pool = [
            "Which coursework or training best prepared you for this role?",
            "How did your education background translate into practical project work?",
        ] + pool
    pool = [q.replace("{skill}", skill) for q in pool]
    return [
        GeneratedQuestion(
            skill=skill, question=q, difficulty="standard",
            rationale=f"Targeted at the identified gap in {skill} ({assessment.label.lower()}).",
            source="template",
        )
        for q in pool[:count]
    ]


# ---------------------------------------------------------------------------
# LLM generation
# ---------------------------------------------------------------------------
def _llm_generate(ai_service, gaps: list[SkillAssessment], *, role_title: str, jd_text: str):
    items = [
        {
            "skill": a.skill,
            "category": a.requirement.category,
            "importance": a.requirement.importance,
            "status": a.status,
            "evidence_summary": a.evidence_summary[:500],
            "gap_reason": a.gap_reason[:500],
        }
        for a in gaps[:8]
    ]
    payload = llm_json(ai_service, "gap.roadmap_generation", {
        "role_title": role_title or "(not provided)",
        "job_description_excerpt": (jd_text or "")[:3000],
        "items": json.dumps(items, ensure_ascii=False),
    }, temperature=0.3, max_tokens=3400)
    if not payload:
        return [], []
    by_key = {a.requirement.key(): a for a in gaps}
    topics: list[RoadmapTopic] = []
    raw_topics = payload.get("topics")
    if isinstance(raw_topics, list):
        for item in raw_topics:
            if not isinstance(item, dict):
                continue
            assessment = _match_gap(str(item.get("topic") or item.get("skill") or ""), by_key)
            if assessment is None:
                continue
            key = assessment.requirement.key()
            priority = str(item.get("priority") or "").strip().lower()
            if priority not in {PRIORITY_HIGH, PRIORITY_MEDIUM, PRIORITY_LOW}:
                priority = priority_for(assessment)
            concepts = [str(c).strip()[:160] for c in (item.get("concepts") or []) if str(c).strip()][:8]
            related = [str(q).strip()[:400] for q in (item.get("interview_questions") or []) if str(q).strip()][:4]
            topics.append(RoadmapTopic(
                skill_key=key,
                topic=assessment.skill,
                priority=priority,
                why_it_matters=str(item.get("why_it_matters") or assessment.why_it_matters)[:1200],
                concepts=concepts,
                exercise=str(item.get("exercise") or "")[:1200],
                expected_outcome=str(item.get("expected_outcome") or "")[:1200],
                related_questions=related,
            ))
    questions: list[GeneratedQuestion] = []
    raw_questions = payload.get("questions")
    if isinstance(raw_questions, list):
        for item in raw_questions:
            if not isinstance(item, dict):
                continue
            assessment = _match_gap(str(item.get("skill") or ""), by_key)
            if assessment is None:
                continue
            question = str(item.get("question") or "").strip()
            if not question:
                continue
            questions.append(GeneratedQuestion(
                skill=assessment.skill,
                question=question[:600],
                difficulty=str(item.get("difficulty") or "standard").strip().lower()[:32],
                rationale=str(item.get("rationale") or "")[:600],
                source="llm",
            ))
    return topics, questions


def _match_gap(name: str, by_key: dict[str, SkillAssessment]) -> SkillAssessment | None:
    """Match an LLM-provided topic/skill name to a real identified gap.

    Exact key first; then a whole-word containment match ("TensorFlow
    Implementation" -> "TensorFlow"). An unrelated topic never matches, so the
    roadmap cannot contain items that are not backed by a gap.
    """
    key = normalize_skill(name).casefold()
    if not key:
        return None
    if key in by_key:
        return by_key[key]
    best = None
    for gap_key, assessment in by_key.items():
        if not gap_key:
            continue
        pattern = r"(?<![a-z0-9])" + re.escape(gap_key) + r"(?![a-z0-9])"
        if re.search(pattern, key) and (best is None or len(gap_key) > len(best[0])):
            best = (gap_key, assessment)
    return best[1] if best else None


def _q_key(skill: str) -> str:
    return normalize_skill(skill).casefold()


def _dedupe_questions(questions: list[GeneratedQuestion]) -> list[GeneratedQuestion]:
    """Drop exact and near-duplicate questions (same wording, different words)."""
    seen: list[set[str]] = []
    out = []
    for q in questions:
        tokens = set(re.findall(r"[a-z0-9]+", q.question.lower())) - {
            "a", "an", "the", "is", "are", "do", "does", "you", "your", "and", "or",
            "to", "of", "in", "on", "for", "with", "how", "what", "which", "would",
            "explain", "describe",
        }
        if not tokens:
            continue
        duplicate = any(
            len(tokens & previous) / max(1, len(tokens | previous)) >= 0.85
            for previous in seen
        )
        if duplicate:
            continue
        seen.append(tokens)
        out.append(q)
    return out
