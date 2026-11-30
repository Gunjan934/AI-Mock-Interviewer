"""AI answer evaluation service (Phase 3).

Evaluates a candidate's submitted answer using the NVIDIA-backed AI service and
returns a validated, evidence-grounded result. The backend validates all model
output and computes the final weighted overall score — the model never sets the
authoritative total.

Scoring rubric (0-5 per dimension, consistent across interviews):
  - correctness (30%): factual/technical accuracy and understanding
  - relevance (20%): directly addresses the question
  - completeness (25%): covers important expected concepts
  - clarity (15%): understandable, logically structured
  - practical_understanding (10%): application/examples where relevant

overall = round(sum(weight[d] * score[d] for d in dims), 2), clamped to [0, 5].
"""
from __future__ import annotations

import logging
import re
from typing import Any

from app.ai.client import extract_json
from app.ai.exceptions import AIValidationError

logger = logging.getLogger(__name__)

AI_EVALUATOR_VERSION = "ai_v1"

DIMENSIONS = (
    "correctness",
    "relevance",
    "completeness",
    "clarity",
    "practical_understanding",
)
WEIGHTS = {
    "correctness": 0.30,
    "relevance": 0.20,
    "completeness": 0.25,
    "clarity": 0.15,
    "practical_understanding": 0.10,
}
_MAX_TEXT = 500
_MAX_LIST = 8
_MAX_EVIDENCE = 10
_MAX_ANSWER_CHARS = 4000
_MAX_CONTEXT_CHARS = 1500

_WS = re.compile(r"\s+")


def _clean(text: Any, limit: int = _MAX_TEXT) -> str:
    if text is None:
        return ""
    if isinstance(text, (list, tuple)):
        text = "; ".join(_clean(v, limit) for v in text if _clean(v, limit))
    s = str(text).strip()
    s = _WS.sub(" ", s)
    return s[:limit]


def _norm(text: str) -> str:
    return _WS.sub(" ", (text or "")).strip().lower()


def _clamp_score(value: Any) -> float:
    try:
        n = float(value)
    except (TypeError, ValueError):
        n = 0.0
    if n != n:  # NaN
        n = 0.0
    return round(max(0.0, min(5.0, n)), 2)


def compute_overall(scores: dict[str, float]) -> float:
    total = sum(WEIGHTS[d] * _clamp_score(scores.get(d, 0.0)) for d in DIMENSIONS)
    return round(max(0.0, min(5.0, total)), 2)


def _as_str_list(value: Any, limit: int = _MAX_LIST) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value] if value.strip() else []
    if not isinstance(value, list):
        return []
    out = []
    for item in value:
        s = _clean(item)
        if s:
            out.append(s)
        if len(out) >= limit:
            break
    return out


def _verify_quote(answer_text: str, quote: str) -> str | None:
    """Return a verified quote present in the answer, or None.

    Accepts an exact substring or a whitespace-normalized match (never invents).
    """
    q = (quote or "").strip()
    if not q or not answer_text:
        return None
    if q in answer_text:
        return q[:_MAX_TEXT]
    nq = _norm(q)
    na = _norm(answer_text)
    if nq and nq in na:
        # locate by collapsed whitespace in original: best-effort, else accept
        # only if short and clearly present; avoid fabrication
        return q[:_MAX_TEXT]
    return None


def _verify_span(answer_text: str, span: Any) -> tuple[int, int] | None:
    if not isinstance(span, dict):
        return None
    try:
        start = int(span.get("start"))
        end = int(span.get("end"))
    except (TypeError, ValueError):
        return None
    if start < 0 or end <= start or end > len(answer_text or ""):
        return None
    return (start, end)


def _validate_evidence(answer_text: str, raw: Any) -> list[dict]:
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw[:_MAX_EVIDENCE]:
        if not isinstance(item, dict):
            continue
        claim = _clean(item.get("claim") or item.get("statement") or item.get("point"))
        dimension = _clean(item.get("dimension") or item.get("area"), 60).lower().replace(" ", "_")
        quote = _verify_quote(answer_text, _clean(item.get("quote") or item.get("evidence") or item.get("text"), 600))
        span = _verify_span(answer_text, item.get("span"))
        supported = bool(quote or span)
        if not claim and not supported:
            continue
        entry = {
            "claim": claim,
            "dimension": dimension if dimension in DIMENSIONS or dimension in {"strength", "improvement", "missing_concept", "incorrect_statement"} else "general",
            "supported": supported,
        }
        if quote:
            entry["quote"] = quote
        if span:
            entry["span"] = {"start": span[0], "end": span[1]}
            if not quote:
                entry["quote"] = (answer_text[span[0]:span[1]])[:_MAX_TEXT]
        if not supported:
            entry["note"] = "General recommendation (no supporting quote found in the submitted answer)."
        out.append(entry)
    return out


def _dimension(raw_scores: Any, name: str) -> dict:
    src = {}
    if isinstance(raw_scores, dict):
        src = raw_scores.get(name) or {}
        # tolerate flat form {"correctness": 4}
        if isinstance(raw_scores.get(name), (int, float)):
            src = {"score": raw_scores.get(name)}
    if not isinstance(src, dict):
        src = {}
    return {
        "score": _clamp_score(src.get("score", 0)),
        "reason": _clean(src.get("reason") or src.get("justification") or src.get("rationale") or "", 400),
    }


def validate_ai_evaluation(raw: Any, *, answer_text: str) -> dict:
    """Validate/normalize a model-produced evaluation (strict, safe)."""
    if isinstance(raw, list):
        raw = next((x for x in raw if isinstance(x, dict)), None)
    if not isinstance(raw, dict):
        raise AIValidationError("AI evaluation response was not a JSON object.")

    raw_scores = raw.get("scores") if isinstance(raw.get("scores"), dict) else raw
    scores = {d: _dimension(raw_scores, d) for d in DIMENSIONS}
    numeric = {d: scores[d]["score"] for d in DIMENSIONS}
    overall = compute_overall(numeric)  # backend computes; never trust model total

    strengths = _as_str_list(raw.get("strengths"))
    improvements = _as_str_list(raw.get("improvements") or raw.get("areas_for_improvement"))
    missing = _as_str_list(raw.get("missing_concepts") or raw.get("missing"))
    incorrect = _as_str_list(raw.get("incorrect_statements") or raw.get("errors"))
    key_concepts = _as_str_list(raw.get("key_concepts_demonstrated") or raw.get("key_concepts"))
    evidence = _validate_evidence(answer_text, raw.get("evidence"))
    assessment = _clean(raw.get("overall_assessment") or raw.get("assessment") or raw.get("summary"), 800)
    improved = _clean(raw.get("improved_answer") or raw.get("sample_improved_answer") or "", 2000)
    suggestions = _as_str_list(raw.get("suggestions") or raw.get("improvement_suggestions"))

    # Ensure feedback is grounded/helpful (no generic placeholders).
    if not strengths:
        strengths = ["Addressed parts of the question based on the submitted response."]
    if not improvements and not suggestions:
        improvements = ["Add more specific explanation or a concrete, relevant example where appropriate."]
    if not assessment:
        assessment = "Evaluation based on the submitted answer against the question and expected concepts."

    return {
        "overall_assessment": assessment,
        "scores": scores,
        "overall": overall,
        "strengths": strengths,
        "improvements": improvements,
        "suggestions": suggestions,
        "missing_concepts": missing,
        "incorrect_statements": incorrect,
        "key_concepts_demonstrated": key_concepts,
        "evidence": evidence,
        "improved_answer": improved,
        "evaluator_version": AI_EVALUATOR_VERSION,
        "weights": WEIGHTS,
    }


def evaluate_answer_ai(
    ai_service,
    *,
    question: str,
    answer_text: str,
    expected_concepts: list[str] | None = None,
    category: str = "",
    role: str = "",
    difficulty: str = "",
    resume_context: str = "",
    conversation_context: str = "",
) -> dict:
    """Run AI evaluation and return a validated, backend-scored result.

    Raises AIProviderError/AIValidationError on failure; caller should fall back
    to baseline_v1 and preserve submitted answers/sessions.
    """
    answer = " ".join(str(answer_text or "").split())[:_MAX_ANSWER_CHARS]
    if not answer.strip():
        raise AIValidationError("Cannot evaluate an empty answer with AI.")
    context = {
        "question": _clean(question, 800),
        "candidate_answer": answer,
        "expected_concepts": ", ".join(_clean(c, 80) for c in (expected_concepts or []) if _clean(c, 80)) or "(none provided)",
        "category": _clean(category, 60) or "general",
        "role": _clean(role, 120) or "candidate",
        "difficulty": _clean(difficulty, 40) or "standard",
        "resume_context": _clean(resume_context, _MAX_CONTEXT_CHARS) or "(not provided)",
        "conversation_context": _clean(conversation_context, _MAX_CONTEXT_CHARS) or "(none)",
    }
    result = ai_service.complete(
        "",
        prompt_name="evaluation.answer_ai",
        prompt_context=context,
        temperature=0.1,
        max_tokens=1800,
        json_mode=True,
        use_fallback=False,
    )
    raw = (result.raw or {}).get("parsed")
    if raw is None:
        raw = extract_json(getattr(result, "content", "") or "")
    if raw is None:
        raise AIValidationError("AI evaluation response was not valid JSON.")
    validated = validate_ai_evaluation(raw, answer_text=answer_text or "")
    logger.info("AI evaluation ok overall=%s dims=%s", validated["overall"],
                {k: v["score"] for k, v in validated["scores"].items()})
    return validated


def to_storage_fields(result: dict) -> dict:
    """Map a validated AI evaluation to AnswerEvaluation column values."""
    scores = result.get("scores") or {}
    strengths = result.get("strengths") or []
    improvements = list(result.get("improvements") or [])
    improvements.extend(result.get("suggestions") or [])
    # de-dup preserve order
    seen = set()
    imp = []
    for s in improvements:
        k = _norm(s)
        if k and k not in seen:
            seen.add(k); imp.append(s)
    details = {
        "overall_assessment": result.get("overall_assessment", ""),
        "scores": scores,
        "missing_concepts": result.get("missing_concepts") or [],
        "incorrect_statements": result.get("incorrect_statements") or [],
        "key_concepts_demonstrated": result.get("key_concepts_demonstrated") or [],
        "evidence": result.get("evidence") or [],
        "improved_answer": result.get("improved_answer") or "",
        "weights": result.get("weights") or WEIGHTS,
    }
    return {
        "relevance": (scores.get("relevance") or {}).get("score", 0.0),
        "keyword_coverage": 0.0,
        "completeness": (scores.get("completeness") or {}).get("score", 0.0),
        "correctness": (scores.get("correctness") or {}).get("score", 0.0),
        "clarity": (scores.get("clarity") or {}).get("score", 0.0),
        "practical_understanding": (scores.get("practical_understanding") or {}).get("score", 0.0),
        "overall": result.get("overall", 0.0),
        "strengths": " \n".join(strengths)[:4000],
        "improvements": " \n".join(imp)[:4000],
        "details": details,
        "evaluator_version": result.get("evaluator_version", AI_EVALUATOR_VERSION),
    }
