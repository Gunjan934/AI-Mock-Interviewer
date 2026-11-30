"""Resume-Based AI Mock Interview service (Phase 8).

Generates resume-grounded interview questions through the NVIDIA-backed
``AIService`` and creates an ``InterviewSession`` that reuses the existing
mock-interview workflow (session model, ``SessionQuestion`` persistence,
existing answer-submission routes, existing AI answer evaluation and the
existing report view).

Design notes:
  * Every resume/session read is ownership-scoped via ``user_id``.
  * Questions are validated with the existing ``validate_questions`` helper.
  * Sessions are rolled back when generation fails or returns nothing.
  * ``ResumeInsufficientError`` covers the case where the model says there
    is not enough resume evidence to generate questions.
"""
from __future__ import annotations

from typing import Any

from flask import current_app

from app.ai.client import AIService, get_ai_service
from app.ai.exceptions import AIValidationError, AIProviderError
from app.ai.services.question_gen import validate_questions
from app.extensions import db
from app.models.interview import STATUS_CREATED, InterviewSession, SessionQuestion
from app.models.resume import Resume
from app.services.candidate_context import build_candidate_context
from app.services.interview_service import _question_spec


class ResumeInsufficientError(ValueError):
    """Raised when the model cannot generate meaningful resume-based questions."""


# Interview type options offered by the Resume-Based Interview section.
RESUME_INTERVIEW_TYPES = ("technical", "project_based", "experience_based", "mixed")

# Map UI difficulty labels to the existing interview difficulty values.
RESUME_DIFFICULTY_MAP = {
    "beginner": "beginner",
    "intermediate": "standard",
    "advanced": "challenging",
    "standard": "standard",
    "challenging": "challenging",
}

_MIN_COUNT = 1
_MAX_COUNT = 10
_DEFAULT_COUNT = 5


def get_resume_for_user(user_id: int, resume_id: int) -> Resume | None:
    """Return the user's own resume, or None (route maps this to 404)."""
    return Resume.query.filter_by(id=int(resume_id), user_id=int(user_id)).first()


def build_resume_facts_text(resume: Resume) -> str:
    """Render extracted resume facts (name/email/phone/skills/education/...) as text."""
    parts = []
    for fact in resume.facts or []:
        value = (fact.field_value or "").strip()
        if value:
            parts.append(f"{fact.field_key}: {value}")
    return "; ".join(parts)[:1500]


def generate_resume_questions(
    ai_service: AIService,
    context: dict,
    *,
    count: int,
    difficulty: str,
    interview_type: str,
    asked: list[str] | None = None,
) -> tuple[list[dict], str]:
    """Generate and validate resume-based questions via NVIDIA.

    Returns ``(questions, message)``. When the model returns an empty set,
    ``questions`` is empty and ``message`` carries the model's explanation
    (e.g. a request for a more complete resume). Raises
    ``AIProviderError``/``AIValidationError`` on provider/validation failure.
    """
    count = max(_MIN_COUNT, min(_MAX_COUNT, int(count)))
    prompt_context = {
        **(context or {}),
        "resume_facts": (context or {}).get("resume_facts") or "",
        "difficulty": difficulty,
        "num_questions": str(count),
        "interview_type": interview_type,
        "exclude_questions": "/// ".join(asked or []) or "(none)",
    }
    raw: Any = ai_service.structured(
        "",
        prompt_name="interview.resume_question_generation",
        prompt_context=prompt_context,
        schema={},
        temperature=0.4,
        max_tokens=2500,
        use_fallback=False,
    )
    message = ""
    if isinstance(raw, dict):
        message = str(raw.get("message") or "").strip()
        raw = raw.get("questions")
    if not isinstance(raw, list):
        raw = []
    try:
        questions = validate_questions(
            raw, count=count, category="technical",
            difficulty=difficulty, asked=asked or [],
        )
    except AIValidationError:
        questions = []
    return questions, message


def create_resume_interview_session(
    resume: Resume,
    *,
    count: int = _DEFAULT_COUNT,
    difficulty: str = "standard",
    role: str = "",
    interview_type: str = "technical",
) -> InterviewSession:
    """Create an AI-mode interview session grounded in *resume*.

    Generates ``count`` resume-based questions and persists them as
    ``SessionQuestion`` rows (source ``ai_generated``). The session is
    created only when at least one usable question is generated.

    Raises:
        ResumeInsufficientError: resume has no facts/summary, or the model
            returned no usable questions (the message asks for a more
            complete resume).
        AIProviderError: the AI service is unavailable.
        AIValidationError: the model response failed validation.
    """
    ai_service = get_ai_service(current_app._get_current_object())
    facts_text = build_resume_facts_text(resume)
    raw_text = (resume.raw_text or "").strip()
    if not facts_text and not raw_text:
        raise ResumeInsufficientError(
            "Your resume does not contain enough information to generate "
            "meaningful questions yet. Upload a more complete resume."
        )

    context = build_candidate_context(
        resume.user_id, role=role, category=interview_type, difficulty=difficulty,
    )
    context["resume_facts"] = facts_text

    session = InterviewSession(
        user_id=resume.user_id,
        role=role or "",
        category=interview_type,
        difficulty=difficulty,
        num_questions=max(_MIN_COUNT, min(_MAX_COUNT, int(count))),
        status=STATUS_CREATED,
        ai_mode=True,
        ai_interview_type="resume",
        topic="",
    )
    db.session.add(session)
    db.session.flush()

    questions, message = generate_resume_questions(
        ai_service, context, count=int(count),
        difficulty=difficulty, interview_type=interview_type,
    )
    if not questions:
        db.session.rollback()
        raise ResumeInsufficientError(
            message
            or "The model could not generate resume-based questions. Upload a more complete resume."
        )
    for i, q in enumerate(questions):
        spec = _question_spec(q)
        db.session.add(SessionQuestion(
            session_id=session.id,
            sequence=i,
            question_text=spec["question_text"],
            keywords=spec.get("keywords") or [],
            source=SessionQuestion.SOURCE_AI,
            ai_metadata=spec.get("ai_metadata"),
        ))
    if not session.turns:
        db.session.rollback()
        raise AIValidationError("AI could not generate resume-based questions.")
    db.session.commit()
    return session
