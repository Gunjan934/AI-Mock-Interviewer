"""Answer evaluation (Phase 3 + optional Phase 4 ML).

``evaluate_answer`` remains the deterministic ``baseline_v1`` evaluator.
``evaluate_submission`` orchestrates AI evaluation (``ai_v1``) when an AI
service is configured, validates structured output, computes the weighted
overall on the backend, and falls back to ``baseline_v1`` on any failure so
submitted answers and interview sessions are never corrupted.

Phase 4 adds an independent ML prediction (separate evaluator kind) that can be
attached to evaluation details when explicitly enabled and a valid artifact
exists. ML never replaces ``baseline_v1``/``ai_v1`` and failures never affect
the primary evaluation or stored answer.
"""
from __future__ import annotations

import logging
import os

from app.nlp.preprocessing import tokenize as _tokens

logger = logging.getLogger(__name__)

EVALUATOR_VERSION = "baseline_v1"


def evaluate_answer(answer_text: str, keywords: list) -> dict:
    words = _tokens(answer_text or "")
    word_count = len(words)
    kw_lower = [k.lower() for k in (keywords or [])]
    matched = [k for k in kw_lower if k.lower() in (answer_text or "").lower()] if answer_text else []
    coverage_ratio = (len(matched) / len(kw_lower)) if kw_lower else (1.0 if word_count >= 30 else word_count / 30)

    keyword_coverage = round(min(5.0, coverage_ratio * 5.0), 2)

    # Relevance: coverage weighted, small penalty for very short answers
    length_factor = min(1.0, word_count / 50.0) if word_count else 0.0
    relevance = round(min(5.0, coverage_ratio * 4.0 + length_factor * 1.0), 2)

    # Completeness: rewards substantive answers up to ~120 words
    if word_count >= 120:
        completeness = 5.0
    elif word_count >= 60:
        completeness = 4.0
    elif word_count >= 30:
        completeness = 3.0
    elif word_count >= 10:
        completeness = 2.0
    elif word_count > 0:
        completeness = 1.0
    else:
        completeness = 0.0

    overall = round((keyword_coverage + relevance + completeness) / 3.0, 2)

    if overall >= 4.0:
        strengths = "Good coverage of expected topics with a substantive answer."
        improvements = "Add a concrete example or measurable outcome to strengthen it."
    elif overall >= 2.5:
        strengths = "Partially addresses the question."
        missing = [k for k in kw_lower if k not in matched]
        improvements = (
            f"Expand on: {', '.join(missing[:3])}." if missing else "Add more specifics and an example."
        )
    elif word_count == 0:
        strengths = "No answer provided."
        improvements = "Attempt the question with at least 2-3 relevant points."
    else:
        strengths = "Answer started."
        improvements = "Answer is too short or off-topic; address the expected keywords directly."

    return {
        "relevance": relevance,
        "keyword_coverage": keyword_coverage,
        "completeness": completeness,
        "correctness": 0.0,
        "clarity": 0.0,
        "practical_understanding": 0.0,
        "overall": overall,
        "matched_keywords": matched,
        "word_count": word_count,
        "strengths": strengths,
        "improvements": improvements,
        "details": None,
        "evaluator_version": EVALUATOR_VERSION,
    }


def _ml_config():
    try:
        from flask import current_app
        cfg = current_app.config
        return (
            bool(cfg.get("ML_ANSWER_EVALUATION_ENABLED", False)),
            cfg.get("ML_MODEL_PATH"),
            cfg.get("ML_MODEL_METADATA_PATH"),
        )
    except Exception:
        enabled = str(os.environ.get("ML_ANSWER_EVALUATION_ENABLED", "0")).strip().lower() in {"1", "true", "yes", "on"}
        return enabled, os.environ.get("ML_MODEL_PATH"), os.environ.get("ML_MODEL_METADATA_PATH")


def _rag_config():
    try:
        from flask import current_app
        return bool(current_app.config.get("RAG_ENABLED", False))
    except Exception:
        return False


def _attach_ml_prediction(result: dict, *, question: str, answer_text: str) -> dict:
    """Optionally attach an independent ML prediction to result details.

    Never mutates primary scores/evaluator_version. Failures are recorded as an
    unavailable/error status so the primary evaluation remains intact.
    """
    if not isinstance(result, dict) or not (answer_text or "").strip():
        return result
    enabled, model_path, metadata_path = _ml_config()
    if not enabled:
        return result

    details = result.get("details")
    if details is None:
        details = {}
    elif not isinstance(details, dict):
        details = {"primary_details": details}

    try:
        from app.ml.predictor import predict_answer_quality

        ml = predict_answer_quality(
            question=question or "",
            answer_text=answer_text or "",
            model_path=model_path,
            metadata_path=metadata_path,
        )
        details["ml_evaluation"] = ml
    except Exception as exc:  # noqa: BLE001 - must never affect primary evaluation
        logger.warning("ML evaluation unavailable/failed: %s", exc)
        details["ml_evaluation"] = {
            "available": False,
            "evaluator_kind": "ml_v1",
            "reason": str(exc),
        }

    out = dict(result)
    out["details"] = details
    return out


def _attach_rag_feedback(result: dict, *, question: str, answer_text: str, ai_service=None, user_id=None) -> dict:
    """Optionally attach RAG-assisted evidence/feedback (separate from rubric scoring).

    Controlled feature: requires RAG enabled, configured AI service, and user context.
    Never changes primary evaluator/scores/overall and never raises.
    """
    if not isinstance(result, dict) or not (answer_text or "").strip():
        return result
    if not _rag_config() or ai_service is None or not getattr(ai_service, "configured", False) or not user_id:
        return result
    details = result.get("details")
    if details is None:
        details = {}
    elif not isinstance(details, dict):
        details = {"primary_details": details}
    if "rag_feedback" in details:
        out = dict(result); out["details"] = details; return out
    try:
        from app.rag.rag_service import rag_answer_feedback
        feedback = rag_answer_feedback(
            user_id=user_id,
            ai_service=ai_service,
            question=question or "",
            candidate_answer=answer_text or "",
        )
        details["rag_feedback"] = feedback
    except Exception as exc:  # noqa: BLE001
        logger.warning("RAG feedback unavailable/failed: %s", exc)
        details["rag_feedback"] = {"available": False, "reason": str(exc)}
    out = dict(result)
    out["details"] = details
    return out


def evaluate_submission(
    answer_text: str,
    keywords: list | None = None,
    *,
    question: str = "",
    category: str = "",
    role: str = "",
    difficulty: str = "",
    resume_context: str = "",
    conversation_context: str = "",
    ai_service=None,
    user_id=None,
    reference_material: str = "",
    interaction_signals: dict | None = None,
    timeout: float | None = None,
) -> dict:
    """Evaluate an answer; prefer AI (ai_v1) when configured, else baseline_v1.

    On any AI/provider/validation failure, falls back to baseline_v1 and logs a
    warning. Never raises for a non-empty answer evaluation path used by routes.

    If ML evaluation is explicitly enabled and available, an independent ML
    prediction is attached to ``details['ml_evaluation']`` without changing the
    primary evaluator, scores, or overall.
    If RAG is enabled and available, separate grounded feedback/evidence may be
    attached to ``details['rag_feedback']`` without affecting rubric scores.

    Integrity: NLP similarity is computed against RELIABLE reference material
    that was actually supplied (question, expected concepts, provided
    reference docs) - never internet content. Similarity + paste/interaction
    signals are EVIDENCE, never proof of cheating; a similar correct technical
    answer is not plagiarism; results are per-candidate and never cached or
    reused across candidates.
    """
    base_keywords = list(keywords or [])
    # Compute NLP similarity against available reliable reference material.
    reference_similarity = None
    refs = [r for r in [question, reference_material, " ".join(str(k) for k in base_keywords)] if (r or "").strip()]
    try:
        from app.nlp.similarity import best_reference_similarity

        reference_similarity = best_reference_similarity(answer_text or "", refs)
    except Exception as exc:  # noqa: BLE001 - similarity must never break eval
        logger.warning("NLP similarity failed (non-fatal): %s", exc)
        reference_similarity = {"available": False, "best": None, "reference_count": 0, "per_reference": []}
    primary = None
    if ai_service is not None and getattr(ai_service, "configured", False) and (answer_text or "").strip():
        try:
            from app.ai.services.answer_eval import evaluate_answer_ai

            primary = evaluate_answer_ai(
                ai_service,
                question=question,
                answer_text=answer_text,
                expected_concepts=base_keywords,
                category=category,
                role=role,
                difficulty=difficulty,
                resume_context=resume_context,
                conversation_context=conversation_context,
                reference_material=reference_material or " ".join(refs[1:]) or (question or ""),
                reference_similarity=reference_similarity,
                interaction_signals=interaction_signals,
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001 - fallback must keep session safe
            logger.warning("AI evaluation failed, falling back to baseline_v1: %s", exc)
            primary = None
    if primary is None:
        primary = evaluate_answer(answer_text, base_keywords)

    primary = _attach_integrity_signals(
        primary, reference_similarity=reference_similarity, interaction_signals=interaction_signals)
    # Conservative NLP confirmed-match (only vs EXPLICIT supplied reference
    # material; never internet; one score alone != accusation; correctness
    # preserved; originality lowered separately; reason recorded). Requires
    # multiple complementary signals, not a single similarity score.
    primary = _apply_confirmed_match(primary, reference_material=reference_material,
                                     reference_similarity=reference_similarity)
    primary = _attach_ml_prediction(primary, question=question, answer_text=answer_text)
    # Resolve user context best-effort for RAG-assisted feedback (separate feature).
    if user_id is None:
        try:
            from flask_login import current_user
            if getattr(current_user, "is_authenticated", False):
                user_id = getattr(current_user, "id", None)
        except Exception:
            user_id = None
    return _attach_rag_feedback(primary, question=question, answer_text=answer_text, ai_service=ai_service, user_id=user_id)


def _apply_confirmed_match(result: dict, *, reference_material: str = "", reference_similarity=None) -> dict:
    if not isinstance(result, dict):
        return result
    if not (reference_material or "").strip():
        return result  # only confirmed against explicitly supplied reliable reference
    sim = reference_similarity or {}
    best = (sim or {}).get("best") or {}
    if not sim.get("available"):
        return result
    # require MULTIPLE complementary verbatim signals; never one score alone.
    verbatim = (best.get("edit_ratio", 0) >= 0.98 and best.get("ngram_overlap", 0) >= 0.95
                and best.get("tfidf_cosine", 0) >= 0.85)
    if not verbatim:
        return result
    out = dict(result)
    details = out.get("details")
    if not isinstance(details, dict):
        details = {}
    else:
        details = dict(details)
    integ = details.get("integrity") if isinstance(details.get("integrity"), dict) else {}
    integ = dict(integ)
    integ["level"] = "confirmed_matching_content"
    integ["confirmed_matching_content"] = True
    integ["reason"] = integ.get("reason") or (
        "Near-verbatim match to reliable reference material supplied for this question; "
        "originality reduced. Not proof of misconduct; correctness preserved.")
    integ.setdefault("evidence", []).append("verbatim match vs supplied reference material")
    integ["reference_similarity"] = best.get("composite")
    details["integrity"] = integ
    # originality lowered separately; do not reduce technical correctness
    scores = details.get("scores")
    if isinstance(scores, dict) and isinstance(scores.get("originality"), dict):
        scores = dict(scores); scores["originality"] = {**scores["originality"], "score": min(float(scores["originality"].get("score", 3.0)), 2.0)}
        details["scores"] = scores
    details["originality_score"] = min(float(details.get("originality_score", 3.0) or 3.0), 2.0)
    out["details"] = details
    out["originality_score"] = details["originality_score"]
    # cap overall for confirmed verbatim copying of reference; correctness retained
    try:
        out["overall"] = round(min(float(out.get("overall", 0.0)), 2.5), 2)
    except (TypeError, ValueError):
        pass
    return out


def _attach_integrity_signals(result: dict, *, reference_similarity=None, interaction_signals=None) -> dict:
    """Attach NLP similarity + interaction signals (evidence, never proof).

    Additive only: never changes scores. `details['integrity']` preserves any
    model-produced integrity block and adds precomputed NLP + interaction
    signals. Honest note included. Never fabricates plagiarism evidence.
    """
    if not isinstance(result, dict):
        return result
    details = result.get("details")
    if details is None:
        details = {}
    elif not isinstance(details, dict):
        details = {"primary_details": details}
    integrity = details.get("integrity")
    if not isinstance(integrity, dict):
        integrity = {}
    if reference_similarity is not None:
        integrity.setdefault("nlp_reference_similarity", reference_similarity)
    if interaction_signals:
        integrity.setdefault("interaction_signals", interaction_signals)
    integrity.setdefault("level", "none")
    integrity.setdefault("confirmed_matching_content", integrity.get("level") == "confirmed_matching_content")
    integrity.setdefault("suspicious", integrity.get("level") == "suspicious")
    integrity.setdefault("insufficient_explanation", integrity.get("level") == "insufficient_explanation")
    integrity.setdefault("note", (
        "Similarity/originality and paste/interaction signals are evidence, not proof "
        "of cheating; a pasted answer and a genuinely written answer can be identical; "
        "not every copied answer can be reliably detected."))
    details["integrity"] = integrity
    out = dict(result)
    out["details"] = details
    return out


def combined_answer_report(
    *,
    content_evaluation: dict | None = None,
    audio_analysis: dict | None = None,
    transcript_text: str | None = None,
) -> dict:
    """Combined per-answer report. Extends (does NOT replace) evaluate_submission.

    A. Content evaluation (existing scoring, unchanged): relevance, technical
       correctness, completeness, concept coverage, explanation quality,
       clarity. Scores come from evaluate_submission and are NOT modified.
    B. Speech-delivery feedback (separate): pace, pauses, filler/repeated
       words, clarity, duration. NOT a second scoring engine; NEVER reduces
       technical correctness; camera/monitoring events are not inputs here.

    `content_evaluation` is the dict returned by evaluate_submission (or read
    from AnswerEvaluation). `audio_analysis` is from audio_analysis_service.
    """
    content = content_evaluation or {}
    audio = audio_analysis or {}
    details = content.get("details") or {}

    def _f(*names, default=None):
        for n in names:
            if content.get(n) is not None:
                return content.get(n)
        return default

    suggested = (
        details.get("improved_answer")
        or content.get("suggested_improved_answer")
        or audio.get("suggested_improved_answer")
    )

    combined = {
        # A. content evaluation (unchanged existing scores)
        "content_score": _f("overall"),
        "relevance_score": _f("relevance"),
        "completeness_score": _f("completeness"),
        "technical_accuracy_feedback": (
            _f("strengths", default="") or details.get("overall_assessment") or ""
        ),
        "improvements": _f("improvements", default="") or "",
        "suggested_improved_answer": suggested,
        # transcript (what the candidate actually said)
        "transcript_text": transcript_text if transcript_text is not None else (content.get("transcript_text")),
        # B. speech delivery (separate; never affects content score)
        "speech_delivery_feedback": audio.get("delivery_feedback", ""),
        "clarity_feedback": audio.get("clarity_feedback", ""),
        "speaking_pace_wpm": audio.get("speaking_pace_wpm"),
        "answer_duration_seconds": audio.get("answer_duration_seconds"),
        "filler_word_observations": {
            "count": audio.get("filler_word_count", 0),
            "examples": audio.get("filler_word_examples", []),
        },
        "repeated_word_observations": {
            "count": audio.get("repeated_word_count", 0),
            "examples": audio.get("repeated_word_examples", []),
        },
        "pause_information": audio.get("pause_information", {}),
        "areas_for_improvement": list(dict.fromkeys(
            [s for s in [content.get("improvements")] if s]
            + list(audio.get("areas_for_improvement", []))
        )),
        # honesty
        "evaluator_version": content.get("evaluator_version"),
        # new evaluation dimensions + integrity (additive)
        "reasoning_score": details.get("reasoning_score"),
        "originality_score": details.get("originality_score"),
        "integrity": details.get("integrity"),
        "note": (
            "Content scoring uses your answer text (including transcribed speech). "
            "Speech-delivery feedback is separate and never reduces technical correctness. "
            "Camera/screen monitoring events are not used in scoring. "
            "Originality/integrity signals are separate and never proof of cheating."
        ),
    }
    return combined
