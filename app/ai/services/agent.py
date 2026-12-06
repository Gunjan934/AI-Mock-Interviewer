"""AI Interview Agent (Phase 2).

The agent *recommends* the next conversational move as structured JSON;
the backend validates the recommendation and is the only component that
changes interview state. Allowed actions: FOLLOW_UP, CLARIFY,
NEXT_QUESTION, FINISH. A configurable per-question follow-up limit,
duplicate-question check and provider/validation failure handling make
the safe default NEXT_QUESTION (or FINISH when nothing remains).
"""
from __future__ import annotations

import logging

from app.ai.exceptions import AIProviderError, AIValidationError
from app.nlp.preprocessing import dedupe_key as normalize_text  # compatibility alias

logger = logging.getLogger(__name__)

ACTION_FOLLOW_UP = "FOLLOW_UP"
ACTION_CLARIFY = "CLARIFY"
ACTION_NEXT = "NEXT_QUESTION"
ACTION_FINISH = "FINISH"
VALID_ACTIONS = {ACTION_FOLLOW_UP, ACTION_CLARIFY, ACTION_NEXT, ACTION_FINISH}

AGENT_ACTION_SCHEMA = {
    "type": "object",
    "required": ["action"],
    "keys": {"action": {"type": "string"}},
}
MESSAGE_SCHEMA = {
    "type": "object",
    "required": ["question"],
    "keys": {"question": {"type": "string"}},
}
ADAPTIVE_SCHEMA = {
    "type": "object",
    "required": ["suggested_difficulty"],
    "keys": {"suggested_difficulty": {"type": "string"}},
}

_MAX_MESSAGE_CHARS = 500
_MAX_ANSWER_CHARS = 2000


_ACTION_ALIASES = {
    "NEXT": ACTION_NEXT,
    "NEXT_QUESTION": ACTION_NEXT,
    "MOVE_ON": ACTION_NEXT,
    "ADVANCE": ACTION_NEXT,
    "CONTINUE": ACTION_NEXT,
    "ASK_FOLLOW_UP": ACTION_FOLLOW_UP,
    "FOLLOWUP": ACTION_FOLLOW_UP,
    "FOLLOW_UP_QUESTION": ACTION_FOLLOW_UP,
    "REQUEST_CLARIFICATION": ACTION_CLARIFY,
    "CLARIFICATION": ACTION_CLARIFY,
    "END": ACTION_FINISH,
    "COMPLETE": ACTION_FINISH,
    "DONE": ACTION_FINISH,
}


def _pick(raw: dict, *keys: str):
    for key in keys:
        if key in raw and raw[key] is not None:
            return raw[key]
    return None


def _coerce_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " ".join(_coerce_text(v) for v in value if _coerce_text(v)).strip()
    return str(value).strip()


def _norm_action(action) -> str:
    name = _coerce_text(action).upper().replace("-", "_").replace(" ", "_")
    return _ACTION_ALIASES.get(name, name)


def validate_decision(raw, *, asked_texts: list[str], follow_ups_used: int,
                      follow_up_limit: int) -> dict:
    """Normalise/validate an action-selection result; raise AIValidationError.

    Tolerates harmless formatting differences (missing optional reason, common
    action aliases, alternative key names) but strictly validates allowed
    actions and follow-up limits. The backend owns state transitions.
    """
    if not isinstance(raw, dict):
        raise AIValidationError("Agent decision is not a JSON object.")
    action = _norm_action(_pick(raw, "action", "decision", "next_action", "action_type"))
    if action not in VALID_ACTIONS:
        raise AIValidationError(f"Unknown agent action: {action!r}.")
    reason = _coerce_text(_pick(raw, "reason", "explanation", "rationale", "why"))[:500]
    # message for FOLLOW_UP/CLARIFY is generated in a separate step; ignore
    # any model-provided message here.
    if action in (ACTION_FOLLOW_UP, ACTION_CLARIFY):
        if follow_ups_used >= follow_up_limit:
            raise AIValidationError("Follow-up limit reached for this question.")
    return {"action": action, "message": "", "reason": reason}


def agent_prompt_name(category: str) -> str:
    if category in ("technical", "behavioral", "hr"):
        return f"interview.agent.{category}"
    return "interview.agent_action"


def _generate_message(ai_service, prompt_name: str, context: dict,
                      asked_questions: list[str]) -> str:
    raw = ai_service.structured(
        "", prompt_name=prompt_name, prompt_context=context,
        schema=MESSAGE_SCHEMA, temperature=0.3, max_tokens=300,
        use_fallback=False,
    )
    message = str((raw or {}).get("question", "") or "").strip()
    if not message:
        raise AIValidationError("Model returned an empty follow-up/clarification question.")
    if len(message) > _MAX_MESSAGE_CHARS:
        message = message[:_MAX_MESSAGE_CHARS]
    if normalize_text(message) in {normalize_text(t) for t in asked_questions}:
        raise AIValidationError("Agent proposed an already-asked question.")
    return message


def decide(ai_service, *, category: str, role: str, difficulty: str,
           current_question: str, candidate_answer: str,
           asked_questions: list[str], follow_ups_used: int,
           follow_up_limit: int, main_answered: int,
           questions_remaining: int, mode: str = "general",
           jd_title: str = "", jd_requirements: str = "",
           role_profile: str = "", role_family_label: str = "",
           question_type: str = "", skill: str = "",
           job_family: str = "", reason_hint: str = "") -> dict:
    """Two-step agent decision (validated dict).

    Step 1 (agent_action prompt): FOLLOW_UP | CLARIFY | NEXT_QUESTION |
    FINISH. Step 2 (only when needed): the follow-up or clarification
    message is generated with its dedicated prompt. NEXT_QUESTION/FINISH
    never involve message generation.

    Follow-ups are kept strictly relevant to the selected job role and the
    current question; job context (title/requirements/role profile) is
    passed through to both steps when available.
    """
    try:
        context = {
            "category": category,
            "role": role,
            "difficulty": difficulty,
            "mode": mode,
            "current_question": str(current_question or "")[:500],
            "candidate_answer": " ".join(str(candidate_answer or "").split())[:_MAX_ANSWER_CHARS],
            "asked_questions": "/// ".join(asked_questions) or "(none)",
            "follow_ups_used": str(follow_ups_used),
            "main_answered": str(main_answered),
            "questions_remaining": str(questions_remaining),
            "reason_hint": str(reason_hint or "")[:500],
            # JD-primary role context (never invented; empty when absent)
            "jd_title": str(jd_title or "")[:200],
            "jd_requirements": str(jd_requirements or "")[:1500],
            "role_profile": str(role_profile or "")[:1500],
            "role_family_label": str(role_family_label or job_family or ""),
            "question_type": str(question_type or ""),
            "skill": str(skill or "")[:200],
        }
        # Tolerant parse: extract JSON with formatting tolerance, then apply strict
        # action/state validation. (Avoids brittle pre-schema rejection of harmless
        # differences like missing reason or wrapper shapes.)
        #
        # PERFORMANCE: a SINGLE NVIDIA call returns BOTH the action AND, when
        # applicable, the follow-up/clarification question. Previously this was
        # two sequential calls (action + message). We only fall back to a second
        # `_generate_message` call when a follow-up is chosen but no usable
        # question was returned in this response.
        result = ai_service.complete(
            "",
            prompt_name=agent_prompt_name(category),
            prompt_context=context,
            temperature=0.2,
            max_tokens=500,
            json_mode=True,
            use_fallback=False,
        )
        from app.ai.client import extract_json

        raw = (result.raw or {}).get("parsed")
        if raw is None:
            raw = extract_json(getattr(result, "content", "") or "")
        if raw is None:
            raise AIValidationError("Agent response was not valid JSON.")
        if isinstance(raw, list):
            raw = next((x for x in raw if isinstance(x, dict)), raw[0] if raw else None)
        decision = validate_decision(
            raw, asked_texts=asked_questions,
            follow_ups_used=follow_ups_used, follow_up_limit=follow_up_limit,
        )
        if decision["action"] in (ACTION_FOLLOW_UP, ACTION_CLARIFY):
            inline = _coerce_text(_pick(raw, "question", "message", "follow_up", "clarification"))
            if inline and len(inline) > _MAX_MESSAGE_CHARS:
                inline = inline[:_MAX_MESSAGE_CHARS]
            message = ""
            if inline and normalize_text(inline) not in {normalize_text(t) for t in asked_questions}:
                message = inline
            else:
                # Fallback: one extra call ONLY when no usable inline question.
                prompt_name = (
                    "interview.follow_up_generation"
                    if decision["action"] == ACTION_FOLLOW_UP
                    else "interview.clarify_generation"
                )
                context["reason_hint"] = decision["reason"] or "(follow-up) "
                message = _generate_message(ai_service, prompt_name, context, asked_questions)
            decision["message"] = message
        logger.info("agent decision action=%s follow_ups_used=%s remaining=%s",
                    decision["action"], follow_ups_used, questions_remaining)
        return decision
    except AIProviderError:
        raise
    except AIValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 - agent must never 500 the app
        logger.warning("Agent decision failed unexpectedly: %s", exc)
        raise AIValidationError("AI agent returned an unexpected response.") from exc


_ADAPTIVE_LADDER = ["beginner", "standard", "challenging"]


def suggest_difficulty(ai_service, *, category: str, current_difficulty: str,
                       candidate_answer: str, overall: float,
                       fallback: str) -> str:
    """One-step adaptive hint; falls back to *fallback* on any failure."""
    try:
        raw = ai_service.structured(
            "",
            prompt_name="interview.adaptive_difficulty",
            prompt_context={
                "category": category,
                "current_difficulty": current_difficulty,
                "candidate_answer": " ".join(str(candidate_answer or "").split())[:2000],
                "overall": str(overall if overall is not None else 0),
            },
            schema=ADAPTIVE_SCHEMA,
            temperature=0.3,
            max_tokens=200,
            use_fallback=False,
        )
    except Exception:  # noqa: BLE001 - adaptive hint must never break the flow
        return fallback
    suggested = str((raw or {}).get("suggested_difficulty", "") or "").strip().lower()
    if suggested not in _ADAPTIVE_LADDER:
        return fallback
    if current_difficulty in _ADAPTIVE_LADDER:
        step = _ADAPTIVE_LADDER.index(suggested) - _ADAPTIVE_LADDER.index(current_difficulty)
        if abs(step) > 1:  # never jump more than one level
            step = 1 if step > 0 else -1
            suggested = _ADAPTIVE_LADDER[_ADAPTIVE_LADDER.index(current_difficulty) + step]
    return suggested
