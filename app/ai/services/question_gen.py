"""Dynamic AI interview question generation (Phase 2).

``generate_questions`` asks NVIDIA NIM for a JSON array of questions,
validates/dedupes the result, and returns normalised question dicts.
The orchestration layer (``app.services.interview_service``) owns
persistence and the question-bank fallback; this module owns only the
AI contract: prompt assembly, structured call, and validation.
"""
from __future__ import annotations

import logging

from app.ai.exceptions import AIProviderError, AIValidationError

logger = logging.getLogger(__name__)

QUESTION_TYPES = [
    "conceptual", "applied", "scenario", "behavioral", "hr",
    "practical", "problem_solving",
]
_DIFFICULTY_MAP = {
    "easy": "beginner", "beginner": "beginner", "junior": "beginner",
    "medium": "standard", "standard": "standard", "normal": "standard", "intermediate": "standard",
    "hard": "challenging", "challenging": "challenging", "difficult": "challenging",
    "advanced": "challenging",
}
_VALID_DIFFICULTY = {"beginner", "standard", "challenging"}
_VALID_CATEGORIES = {"technical", "behavioral", "hr", "mixed"}
_MAX_QUESTION_CHARS = 500
_MAX_ITEMS_FROM_MODEL = 20


from app.nlp.preprocessing import dedupe_key as normalize_text  # compatibility alias


def _as_str_list(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


def validate_questions(raw, *, count: int, category: str, difficulty: str,
                       asked: list[str]) -> list[dict]:
    """Validate/dedupe a model-produced payload; return normalised dicts.

    Accepts a list, or ``{"questions": [...]}``. Anything else (or empty)
    raises :class:`AIValidationError` so the caller falls back to the bank.
    """
    if isinstance(raw, dict):
        raw = raw.get("questions")
    if not isinstance(raw, list) or not raw:
        raise AIValidationError("Model response was not a non-empty question array.")
    raw = raw[:_MAX_ITEMS_FROM_MODEL]

    seen = {normalize_text(q) for q in asked}
    out: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "") or "").strip()
        if not question or len(question) > _MAX_QUESTION_CHARS:
            continue
        key = normalize_text(question)
        if key in seen:  # duplicate within batch or vs already-asked
            continue
        seen.add(key)

        cat = str(item.get("category", category) or category).strip().lower()
        if category != "mixed" and category != cat:
            # Model ignored the requested track: trust the request for the
            # stored category, but only when the session is track-specific.
            cat = category
        if cat not in _VALID_CATEGORIES:
            cat = category if category in _VALID_CATEGORIES else "technical"

        diff_raw = str(item.get("difficulty", difficulty) or difficulty).strip().lower()
        diff = _DIFFICULTY_MAP.get(diff_raw, difficulty if difficulty in _VALID_DIFFICULTY else "standard")
        if diff not in _VALID_DIFFICULTY:
            diff = "standard"

        qtype = str(item.get("question_type", "") or "").strip().lower().replace(" ", "_")
        if qtype not in QUESTION_TYPES:
            qtype = "applied" if cat == "technical" else cat

        out.append({
            "question": question,
            "category": cat,
            "difficulty": diff,
            "competency": str(item.get("competency", "") or "").strip()[:128],
            "skill": str(item.get("skill", "") or "").strip()[:128],
            "expected_concepts": _as_str_list(item.get("expected_concepts"))[:10],
            "reason": str(item.get("reason", "") or "").strip()[:500],
            "question_type": qtype,
            "evaluation_focus": str(item.get("evaluation_focus", "") or "").strip()[:200],
        })
        if len(out) >= count:
            break
    return out


QUESTION_GEN_SCHEMA = {"type": "array"}
# Permissive by design: the single-question prompts ask for one JSON object,
# but some models return a one-element array instead. generate_single_question
# normalises both shapes below, so the schema must not reject arrays.
SINGLE_QUESTION_SCHEMA = {}
FOLLOW_UP_SCHEMA = {
    "type": "object",
    "required": ["question"],
    "keys": {"question": {"type": "string"}},
}


def generate_single_question(ai_service, context: dict, *, prompt_name: str,
                             category: str, difficulty: str,
                             asked: list[str]) -> tuple[dict, str | None]:
    """Generate exactly ONE question via *prompt_name*.

    Validates a single question object (dedupe vs *asked*, difficulty
    normalisation, field caps). Raises AIProviderError/AIValidationError
    on failure — AI interview mode never substitutes bank questions.
    """
    try:
        raw = ai_service.structured(
            "",
            prompt_name=prompt_name,
            prompt_context=context,
            schema=SINGLE_QUESTION_SCHEMA,
            temperature=0.4,
            max_tokens=800,
            use_fallback=False,
        )
    except AIProviderError:
        raise
    except AIValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize unexpected failures
        logger.warning("Single-question generation failed unexpectedly: %s", exc)
        raise AIValidationError("AI question generation failed due to an unexpected response or service error.") from exc
    try:
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        if not isinstance(raw, dict):
            raise AIValidationError("Model response was not a question object.")
        questions = validate_questions(
            [raw], count=1, category=category,
            difficulty=difficulty, asked=asked,
        )
    except AIProviderError:
        raise
    except AIValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize unexpected failures
        logger.warning("Single-question validation failed unexpectedly: %s", exc)
        raise AIValidationError("AI question generation returned an invalid response.") from exc
    if not questions:
        raise AIValidationError("Model returned no usable question.")
    model = getattr(getattr(ai_service, "provider", None), "model", None) or None
    logger.info("single question generated prompt=%s model=%s", prompt_name, model)
    return questions[0], model


def generate_questions(ai_service, context: dict, *, count: int,
                       category: str, difficulty: str) -> tuple[list[dict], str | None]:
    """Ask the AI service for *count* dynamic questions.

    Returns ``(questions, model)`` where *questions* may be shorter than
    *count* (caller tops up from the bank). Raises :class:`AIProviderError`
    / :class:`AIValidationError` on failure for the caller to fall back.
    """
    prompt_context = {
        **context,
        "num_questions": str(count),
        "question_types": ", ".join(QUESTION_TYPES),
        "exclude_questions": (
            "/// ".join(context.get("asked_questions") or []) or "(none)"
        ),
    }
    try:
        raw = ai_service.structured(
            "",
            prompt_name="interview.question_generation",
            prompt_context=prompt_context,
            schema=QUESTION_GEN_SCHEMA,
            temperature=0.4,
            max_tokens=2000,
            use_fallback=False,
        )
        questions = validate_questions(
            raw, count=count, category=category,
            difficulty=difficulty, asked=context.get("asked_questions") or [],
        )
    except AIProviderError:
        raise
    except AIValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize unexpected failures
        logger.warning("Batch question generation failed unexpectedly: %s", exc)
        raise AIValidationError("AI question generation failed due to an unexpected response or service error.") from exc
    if not questions:
        raise AIValidationError("Model returned no usable questions.")
    model = getattr(getattr(ai_service, "provider", None), "model", None) or None
    logger.info("question generation requested=%s generated=%s model=%s", count, len(questions), model)
    return questions, model
