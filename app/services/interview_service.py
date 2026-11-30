"""Interview session orchestration (60% scope + Phase 2 AI).

The application owns session state. Basic rule-based adaptation:
- weak answer (overall < 2.5): prefer an easier / same-competency question next
- strong answer (overall >= 4.0): prefer a harder question next
- otherwise: next planned question in sequence

Phase 2: AI-mode sessions generate questions via NVIDIA NIM and let the
AI interview agent decide follow-ups; bank sessions keep the rule-based
adaptation above. The agent lives in `app/ai/services/agent.py`.
"""
from __future__ import annotations

import logging

from app.ai.exceptions import AIProviderError, AIValidationError
from app.ai.services.agent import decide as agent_decide
from app.ai.services.agent import suggest_difficulty
from app.ai.services.question_gen import generate_single_question
from app.extensions import db
from app.models.interview import SessionQuestion
from app.models.question import Question

logger = logging.getLogger(__name__)


def _difficulty_rank(d: str) -> int:
    return {"beginner": 0, "standard": 1, "challenging": 2}.get(d, 1)


class CandidateAIError(Exception):
    """Raised when AI interview generation fails; never falls back to the bank."""

    def __init__(self, message: str, *, code: str = "provider_error"):
        super().__init__(message)
        self.message = message
        self.code = code


def pick_questions(role: str, category: str, difficulty: str, count: int):
    """Select initial question list from the bank (deterministic order)."""
    q = Question.query.filter_by(is_active=True)
    if role:
        q = q.filter(Question.role == role)
    if category and category != "mixed":
        q = q.filter(Question.category == category)
    pool = q.order_by(Question.id).all()
    if not pool:  # fallback: any active questions
        pool = Question.query.filter_by(is_active=True).order_by(Question.id).all()
    # Prefer requested difficulty first, then others
    pool_sorted = sorted(pool, key=lambda x: abs(_difficulty_rank(x.difficulty) - _difficulty_rank(difficulty)))
    return (pool_sorted * ((count // max(len(pool_sorted), 1)) + 1))[:count] if pool_sorted else []


def pick_adaptive_next(session, last_overall: float, exclude_ids: set):
    """Rule-based next question. Returns a Question or None."""
    base = Question.query.filter_by(is_active=True)
    if session.role:
        base = base.filter(Question.role == session.role)
    if session.category != "mixed":
        base = base.filter(Question.category == session.category)
    asked_qids = {t.question_id for t in session.turns if t.question_id}
    asked_qids |= set(exclude_ids or set())
    pool = [x for x in base.order_by(Question.id).all() if x.id not in asked_qids]
    if not pool:
        return None
    if last_overall is not None and last_overall < 2.5:
        pool_sorted = sorted(pool, key=lambda x: _difficulty_rank(x.difficulty))
    elif last_overall is not None and last_overall >= 4.0:
        pool_sorted = sorted(pool, key=lambda x: _difficulty_rank(x.difficulty), reverse=True)
    else:
        pool_sorted = pool
    return pool_sorted[0]


def prepare_initial_turns(session, ai_service, *, asked_texts: list[str] | None = None):
    """Prepare the initial turns for a LEGACY BANK session only.

    Bank sessions preload exactly as before (``pick_questions``). AI
    sessions never use this function: the first question is generated
    live via :func:`prepare_ai_first_question`.
    """
    return [
        {"question_id": q.id, "question_text": q.text,
         "keywords": q.keywords or [], "source": SessionQuestion.SOURCE_BANK,
         "ai_metadata": None}
        for q in pick_questions(session.role, session.category,
                               session.difficulty, session.num_questions)
    ]


# ---------------------------------------------------------------------------
# Phase 2 refinement — one-question-at-a-time AI orchestration
# ---------------------------------------------------------------------------
_MODE_PROMPT_FIRST = {
    "resume": "interview.first.resume",
    "general": "interview.first.general",
}


def _question_spec(q: dict, *, source: str = SessionQuestion.SOURCE_AI) -> dict:
    keywords = (q.get("expected_concepts") or [])[:6]
    return {
        "question_id": None,
        "question_text": q["question"],
        "keywords": keywords,
        "source": source,
        "ai_metadata": {
            "category": q.get("category", ""),
            "difficulty": q.get("difficulty", ""),
            "skill": q.get("skill", ""),
            "reason": q.get("reason", ""),
            "expected_concepts": q.get("expected_concepts", []),
            "question_type": q.get("question_type", ""),
            "evaluation_focus": q.get("evaluation_focus", ""),
        },
    }


def _base_context(session, *, asked_texts: list[str] | None = None) -> dict:
    from app.services.candidate_context import build_candidate_context

    return build_candidate_context(
        session.user_id, role=session.role, category=session.category,
        difficulty=session.difficulty,
        job_description_id=session.job_description_id,
        asked_questions=asked_texts or [],
    )


def _require_ai(ai_service) -> None:
    if ai_service is None or not getattr(ai_service, "configured", False):
        raise CandidateAIError(
            "The AI interview service is not configured right now. Please try a "
            "standard (question bank) interview, or contact the administrator.",
            code="not_configured",
        )


def _try_rag_question(session, ai_service, *, difficulty: str, mode: str = "first", last_answer: str = "") -> dict | None:
    """Best-effort RAG-grounded question generation (separate controlled feature).

    Returns a question spec dict when grounded context is available and generation
    succeeds; otherwise returns None so the existing non-RAG generation path runs.
    Never raises for missing deps/no context; preserves existing behavior.
    """
    try:
        from flask import current_app
        if not current_app.config.get("RAG_ENABLED", False):
            return None
        from app.rag.rag_service import rag_interview_question
        payload = rag_interview_question(
            user_id=session.user_id,
            ai_service=ai_service,
            role=session.role or "",
            category=session.category or "",
            difficulty=difficulty or "standard",
            topic=getattr(session, "topic", "") or "",
            app=current_app._get_current_object(),
        )
        if not payload or payload.get("insufficient_context") or not payload.get("question"):
            return None
        q = {
            "question": str(payload.get("question", "")).strip(),
            "category": str(payload.get("category") or session.category or "technical").strip().lower(),
            "difficulty": str(payload.get("difficulty") or difficulty or "standard").strip().lower(),
            "skill": str(payload.get("skill") or "").strip(),
            "expected_concepts": payload.get("expected_concepts") or [],
            "reason": str(payload.get("reason") or "Generated from retrieved knowledge-base context.").strip(),
            "question_type": str(payload.get("question_type") or "applied").strip(),
            "evaluation_focus": str(payload.get("evaluation_focus") or "").strip(),
        }
        if not q["question"]:
            return None
        spec = _question_spec(q)
        meta = spec.get("ai_metadata") or {}
        meta["grounded"] = True
        meta["rag"] = True
        meta["rag_sources"] = payload.get("sources") or payload.get("used_sources") or []
        spec["ai_metadata"] = meta
        return spec
    except Exception:
        logger.debug("RAG question generation unavailable; falling back to standard AI generation", exc_info=True)
        return None


def prepare_ai_first_question(session, ai_service) -> list[dict]:
    """Generate exactly ONE first question for an AI session.

    Resume mode uses the resume-first prompt, general mode the general
    first prompt. Never reads the seeded question bank. Raises
    CandidateAIError on any failure (caller surfaces it to the user).
    """
    _require_ai(ai_service)
    mode = getattr(session, "ai_interview_type", None) or "general"
    if mode not in _MODE_PROMPT_FIRST:
        raise CandidateAIError(f"Unknown interview mode: {mode!r}", code="bad_mode")
    context = _base_context(session)
    difficulty = session.difficulty
    if difficulty == "adaptive":
        difficulty = "standard"  # first question of an adaptive session
    context.update({
        "topic": getattr(session, "topic", "") or "(none)",
        "difficulty": difficulty,
        "exclude_questions": "(none)",
        "skills": context.get("skills", ""),
        "jd_requirements": context.get("jd_requirements", ""),
        "jd_title": context.get("jd_title", ""),
    })
    # Optional RAG-grounded generation (separate controlled feature).
    rag_spec = _try_rag_question(session, ai_service, difficulty=difficulty, mode="first")
    if rag_spec is not None:
        return [rag_spec]
    try:
        q, model = generate_single_question(
            ai_service, context, prompt_name=_MODE_PROMPT_FIRST[mode],
            category=session.category, difficulty=difficulty,
            asked=context.get("asked_questions") or [],
        )
    except (AIProviderError, AIValidationError) as exc:
        logger.warning("First-question generation failed mode=%s code=%s",
                       mode, getattr(exc, "code", "validation_failed"))
        raise CandidateAIError(
            f"AI question generation is unavailable right now "
            f"({getattr(exc, 'code', 'validation_failed')}).",
            code=getattr(exc, "code", "provider_error"),
        ) from exc
    if model:
        session.ai_model = model
    return [_question_spec(q)]


def _next_main_question(session, ai_service, *, last_answer: str,
                        overall: float,
                        current_difficulty: str) -> dict:
    """Generate exactly ONE next main question (adaptive difficulty applied)."""
    _require_ai(ai_service)
    difficulty = current_difficulty
    if session.difficulty == "adaptive":
        difficulty = suggest_difficulty(
            ai_service, category=session.category,
            current_difficulty=current_difficulty,
            candidate_answer=last_answer, overall=overall,
            fallback=current_difficulty,
        )
    asked_texts = _asked_texts(session)
    context = _base_context(session, asked_texts=asked_texts)
    context.update({
        "topic": getattr(session, "topic", "") or "(none)",
        "mode": getattr(session, "ai_interview_type", None) or "general",
        "difficulty": difficulty,
        "last_answer": " ".join(str(last_answer or "").split())[:2000],
        "exclude_questions": "/// ".join(asked_texts) or "(none)",
    })
    # Optional RAG-grounded generation (separate controlled feature).
    rag_spec = _try_rag_question(session, ai_service, difficulty=difficulty, mode="next", last_answer=last_answer)
    if rag_spec is not None:
        return rag_spec
    try:
        q, model = generate_single_question(
            ai_service, context, prompt_name="interview.next_question",
            category=session.category, difficulty=difficulty,
            asked=asked_texts,
        )
    except (AIProviderError, AIValidationError) as exc:
        raise CandidateAIError(
            f"AI question generation is unavailable right now "
            f"({getattr(exc, 'code', 'validation_failed')}).",
            code=getattr(exc, "code", "provider_error"),
        ) from exc
    if model:
        session.ai_model = model
    return _question_spec(q)


def _asked_texts(session) -> list[str]:
    return [t.question_text for t in session.turns]


def append_next_ai_question(session, ai_service, *, reference_turn,
                            last_answer: str, overall: float):
    """Generate one next AI question and append it to the session.

    This is the shared "advance" step for the three places that move an AI
    interview forward without asking the agent: gap recovery in room(),
    the skip branch of answer(), and skip(). It always uses the same NVIDIA
    prompt (``interview.next_question``) through :func:`_next_main_question`,
    so question generation has one implementation instead of three copies.

    ``reference_turn`` supplies the difficulty of the question just answered
    (it may be None during gap recovery). Raises CandidateAIError on failure
    so the caller can show the same user-facing message as before.
    """
    metadata = reference_turn.ai_metadata if reference_turn is not None else None
    difficulty = (metadata or {}).get("difficulty") or session.difficulty
    if difficulty == "adaptive":
        difficulty = "standard"

    spec = _next_main_question(
        session, ai_service,
        last_answer=last_answer, overall=overall, current_difficulty=difficulty,
    )
    turn = SessionQuestion(
        session_id=session.id,
        question_id=None,
        sequence=max((t.sequence for t in session.turns), default=-1) + 1,
        question_text=spec["question_text"],
        keywords=spec.get("keywords") or [],
        source=spec["source"],
        ai_metadata=spec.get("ai_metadata"),
    )
    db.session.add(turn)
    return turn


def advance_ai_interview(session, ai_service, *, current_turn,
                         answer_text: str, overall: float) -> dict:
    """One-step AI orchestration after an answer has been saved & scored.

    Returns a dict describing what happened:
      {"kind": "follow_up"|"next_question"|"finished", ...}
    Raises CandidateAIError when NVIDIA fails — the caller must surface
    it and persist nothing, so the session never corrupts.
    """
    follow_used = follow_ups_used_on(session, current_turn)
    limit = 2
    try:
        from flask import current_app

        limit = int(current_app.config.get("AI_MAX_FOLLOW_UPS", 2))
    except Exception:  # pragma: no cover - outside request context
        pass

    decision = safe_agent_decision(
        ai_service, session, current_turn, answer_text,
        overall_for_adaptive=overall,
    )
    if decision.get("fallback") and not getattr(ai_service, "configured", False):
        # AI unavailable right now: proceed with a locally-generated next
        # question only if configured; otherwise surface the error.
        raise CandidateAIError(decision.get("reason") or "AI agent unavailable",
                               code=decision.get("code", "provider_error"))

    if decision.get("action") in ("FOLLOW_UP", "CLARIFY"):
        follow = insert_follow_up(session, current_turn, decision["message"],
                                  decision.get("reason", ""))
        return {"kind": "follow_up", "turn": follow,
                "message": decision["message"], "reason": decision.get("reason", "")}

    # NEXT_QUESTION / FINISH (validated). Finish when no main questions
    # remain unanswered; otherwise generate exactly one new question.
    remaining_main = [
        t for t in session.turns
        if t.answer is None and not t.is_follow_up and t.id != current_turn.id
    ]
    main_done = sum(
        1 for t in session.turns
        if t.answer is not None and not t.is_follow_up
    )
    if decision.get("action") == "FINISH" or main_done >= (session.num_questions or 0):
        if not remaining_main:
            return {"kind": "finished"}

    cur_diff = (current_turn.ai_metadata or {}).get("difficulty") or session.difficulty
    if cur_diff == "adaptive":
        cur_diff = "standard"
    spec = _next_main_question(session, ai_service, last_answer=answer_text,
                               overall=overall, current_difficulty=cur_diff)
    new_seq = max((t.sequence for t in session.turns), default=-1) + 1
    turn = SessionQuestion(
        session_id=session.id, question_id=None, sequence=new_seq,
        question_text=spec["question_text"], keywords=spec.get("keywords") or [],
        source=spec["source"], ai_metadata=spec.get("ai_metadata"),
    )
    session.turns.append(turn)
    return {"kind": "next_question", "turn": turn}


def follow_ups_used_on(session, current_turn) -> int:
    """Answered follow-ups in the chain of the main question owning *current_turn*.

    Walks back to the owning main question, then counts answered
    follow-ups until the next main question — this enforces the cap per
    main question, not per turn.
    """
    turns = list(session.turns)
    # A just-flushed answer can still be cached as None on the relationship;
    # expire so the count below sees the latest DB state.
    try:
        from app.extensions import db
        for _t in turns:
            db.session.expire(_t, ["answer"])
    except Exception:  # pragma: no cover - expiry is best-effort
        pass
    try:
        idx = next(i for i, t in enumerate(turns) if t.id == current_turn.id)
    except StopIteration:
        return 0
    # walk back to the chain's main (non-follow-up) turn
    anchor = idx
    while anchor > 0 and turns[anchor].is_follow_up:
        anchor -= 1
    used = 0
    for t in turns[anchor + 1:]:
        if not t.is_follow_up:
            break
        if t.answer is not None:
            used += 1
    return used


def safe_agent_decision(ai_service, session, turn, answer_text: str, *,
                      overall_for_adaptive: float | None = None) -> dict:
    """Validated agent decision with a safe default — never raises.

    Default is NEXT_QUESTION, or FINISH when no main questions remain.
    For one-at-a-time AI sessions "remain" means the target main-question
    count has not been reached yet (there are no preloaded future turns).
    """
    from flask import current_app

    remaining = [t for t in session.turns if t.answer is None and t.id != turn.id]
    remaining_main = [t for t in remaining if not t.is_follow_up]
    main_answered = sum(
        1 for t in session.turns
        if t.answer is not None and not t.is_follow_up
    )
    if getattr(session, "ai_mode", False):
        # Incremental AI: future mains are generated on demand, so only
        # the target count decides completion.
        default_action = "FINISH" if main_answered >= (session.num_questions or 0) else "NEXT_QUESTION"
    else:
        default_action = "FINISH" if not remaining else "NEXT_QUESTION"
    if ai_service is None or not getattr(ai_service, "configured", False):
        return {"action": default_action, "message": "",
                "reason": "AI agent unavailable; moving on.", "fallback": True}
    limit = int(current_app.config.get("AI_MAX_FOLLOW_UPS", 2))
    try:
        decision = agent_decide(
            ai_service,
            category=session.category, role=session.role,
            difficulty=session.difficulty,
            current_question=turn.question_text,
            candidate_answer=answer_text,
            asked_questions=[
                t.question_text for t in session.turns
                if t.id != turn.id or t.answer is None
            ],
            follow_ups_used=follow_ups_used_on(session, turn),
            follow_up_limit=limit,
            main_answered=main_answered,
            questions_remaining=len(remaining_main),
            mode=getattr(session, "ai_interview_type", None) or "general",
        )
    except (AIProviderError, AIValidationError) as exc:
        logger.warning("Agent decision failed; safe default code=%s",
                       getattr(exc, "code", "validation_failed"))
        return {"action": default_action, "message": "",
                "reason": "Agent unavailable; moving on.", "fallback": True,
                "code": getattr(exc, "code", "provider_error")}
    if decision["action"] == "FINISH" and remaining_main:
        decision = dict(decision, action="NEXT_QUESTION")
    elif decision["action"] == "FINISH" and getattr(session, "ai_mode", False):
        # In incremental AI a preloaded remaining list is always empty;
        # enforce FINISH only when the target count is satisfied.
        if main_answered < (session.num_questions or 0):
            decision = dict(decision, action="NEXT_QUESTION")
    return decision


def insert_follow_up(session, current_turn, message: str, reason: str):
    """Persist a follow-up turn immediately after *current_turn*.

    Subsequent unanswered turns are renumbered (sequences are copied
    snapshots per turn, safe to shift); backend owns all state changes.
    """
    new_sequence = current_turn.sequence + 1
    for t in session.turns:
        if t.sequence >= new_sequence and t.id != current_turn.id:
            t.sequence += 1
    follow = SessionQuestion(
        session_id=session.id, question_id=None, sequence=new_sequence,
        question_text=message, keywords=[], is_follow_up=True,
        source=SessionQuestion.SOURCE_FOLLOW_UP,
        ai_metadata={"action": "FOLLOW_UP", "reason": reason,
                     "follow_up_of_sequence": current_turn.sequence},
    )
    session.turns.append(follow)
    return follow


def compute_session_score(session) -> float | None:
    scores = [
        t.answer.evaluation.overall
        for t in session.turns
        if t.answer and t.answer.evaluation and not t.answer.skipped
    ]
    if not scores:
        return None
    return round(sum(scores) / len(scores), 2)
