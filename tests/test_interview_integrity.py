"""Interview integrity + evaluation-dimension + speed tests (task requirements)."""
import json

import pytest

from app.ai.services.agent import _ACTION_ALIASES  # noqa: F401
from app.ai.services.answer_eval import validate_ai_evaluation, to_storage_fields
from app.nlp.similarity import text_similarity, best_reference_similarity
from app.services.evaluation_service import evaluate_submission
from app.services.interview_service import _local_adaptive_difficulty

ANSWER = "A list is mutable; a tuple is immutable and cannot be changed after creation."


# ---------- NLP similarity ----------

def test_verbatim_match_scores_high():
    m = text_similarity(ANSWER, ANSWER)
    assert m["edit_ratio"] == 1.0 and m["ngram_overlap"] == 1.0 and m["tfidf_cosine"] == 1.0


def test_valid_paraphrase_not_flagged_as_copying():
    a = "Lists can be modified in place after creation."
    b = "A list is mutable, meaning you can change its contents once created."
    sim = best_reference_similarity(a, [b])
    assert sim["available"]
    # similar correct idea but not verbatim; not a confirmed copy
    assert sim["best"]["edit_ratio"] < 0.98
    assert sim["best"]["ngram_overlap"] < 0.95


def test_no_reference_material_available():
    assert best_reference_similarity("anything", [])["available"] is False
    assert best_reference_similarity("anything", ["", "   "])["available"] is False


# ---------- evaluation dimensions ----------

def _base_scores(**over):
    s = {k: {"score": 3, "reason": "r"} for k in
         ["correctness", "relevance", "completeness", "clarity", "practical_understanding"]}
    s.update(over)
    return s


def test_new_dimensions_separated_and_defaults_safe():
    v = validate_ai_evaluation({"scores": _base_scores(), "strengths": ["s"], "improvements": ["i"]}, answer_text=ANSWER)
    assert "reasoning" in v["scores"] and "originality" in v["scores"]
    # unknown originality -> neutral, NOT auto-flagged as cheating
    assert v["scores"]["originality"]["score"] == 3.0
    assert v["integrity"]["level"] == "none"
    assert v["self_contradiction"] is False
    # existing schema preserved (core scores in `scores`, rest top-level)
    for k in ["correctness", "relevance", "completeness", "clarity", "practical_understanding"]:
        assert k in v["scores"]
    for k in ["overall", "strengths", "improvements", "evaluator_version"]:
        assert k in v
    # overall uses existing 5-dim weighted formula, unaffected by originality
    assert v["overall"] == 3.0


def test_reasoning_originality_used_when_provided():
    v = validate_ai_evaluation(
        {"scores": _base_scores(reasoning={"score": 4, "reason": "clear logic"},
                                originality={"score": 1, "reason": "template answer"})},
        answer_text=ANSWER)
    assert v["scores"]["reasoning"]["score"] == 4
    assert v["scores"]["originality"]["score"] == 1
    assert v["originality_score"] == 1


def test_insufficient_explanation_distinct_from_suspicious_and_confirmed():
    v_ins = validate_ai_evaluation({"scores": _base_scores(),
                                    "integrity": {"level": "insufficient_explanation", "reason": "no reasoning in own words"}}, answer_text=ANSWER)
    assert v_ins["integrity"]["level"] == "insufficient_explanation"
    assert v_ins["integrity"]["confirmed_matching_content"] is False

    v_susp = validate_ai_evaluation({"scores": _base_scores(),
                                     "integrity": {"level": "suspicious", "reason": "multiple signals"}}, answer_text=ANSWER)
    assert v_susp["integrity"]["level"] == "suspicious" and v_susp["integrity"]["suspicious"] is True

    v_conf = validate_ai_evaluation({"scores": _base_scores(),
                                     "integrity": {"level": "confirmed_matching_content", "reason": "verbatim vs supplied reference"}}, answer_text=ANSWER)
    assert v_conf["integrity"]["level"] == "confirmed_matching_content"
    assert v_conf["integrity"]["confirmed_matching_content"] is True


def test_suspicious_requires_reason_never_invented():
    v = validate_ai_evaluation({"scores": _base_scores(), "integrity": {"level": "suspicious"}}, answer_text=ANSWER)
    assert v["integrity"]["level"] == "none"  # no invented accusation


def test_self_contradiction_flag():
    v = validate_ai_evaluation({"scores": _base_scores(), "self_contradiction": True, "self_contradiction_note": "claims X and not X"}, answer_text=ANSWER)
    assert v["self_contradiction"] is True


def test_storage_preserves_new_fields_and_existing_schema():
    v = validate_ai_evaluation({"scores": _base_scores(), "strengths": ["s"], "improvements": ["i"],
                                "integrity": {"level": "suspicious", "reason": "x"}}, answer_text=ANSWER)
    st = to_storage_fields(v)
    assert st["details"]["integrity"]["level"] == "suspicious"
    assert "reasoning_score" in st["details"] and "originality_score" in st["details"]
    for k in ["relevance", "keyword_coverage", "completeness", "correctness", "clarity", "practical_understanding", "overall", "strengths", "improvements", "evaluator_version"]:
        assert k in st


def test_correct_well_written_answer_not_penalized_for_originality():
    v = validate_ai_evaluation(
        {"scores": _base_scores(correctness={"score": 5, "reason": "correct"}, relevance={"score": 5, "reason": "on-topic"},
                                completeness={"score": 5, "reason": "complete"}, clarity={"score": 5, "reason": "clear"},
                                practical_understanding={"score": 5, "reason": "applied"}, reasoning={"score": 5, "reason": "sound"},
                                originality={"score": 4, "reason": "own words"})},
        answer_text=ANSWER)
    assert v["overall"] >= 4.5  # well-written correct answer not lowered


# ---------- baseline path still works (no AI) ----------

def test_evaluate_submission_baseline_no_ai():
    r = evaluate_submission(ANSWER, ["list", "tuple"], question="difference list tuple", ai_service=None)
    assert r["evaluator_version"] == "baseline_v1"
    assert r["overall"] >= 0
    # NLP integrity attached honestly, no invented plagiarism
    assert r["details"]["integrity"]["level"] == "none"


def test_evaluate_submission_confirmed_match_only_with_explicit_reference():
    ref = "A list is mutable; a tuple is immutable and cannot be changed after creation."
    r = evaluate_submission(ANSWER, [], question="q", reference_material=ref, ai_service=None)
    integ = r["details"]["integrity"]
    # baseline + NLP verbatim match to explicit reference -> confirmed matching content
    assert integ.get("nlp_reference_similarity", {}).get("available")
    assert integ["level"] == "confirmed_matching_content"
    assert "correctness" not in integ  # correctness not asserted; scoring separate


# ---------- adaptive difficulty without extra AI call ----------

def test_local_adaptive_difficulty():
    assert _local_adaptive_difficulty("standard", 4.5) == "challenging"
    assert _local_adaptive_difficulty("standard", 1.0) == "beginner"
    assert _local_adaptive_difficulty("standard", 3.0) == "standard"
    assert _local_adaptive_difficulty("challenging", 5.0) == "challenging"
    assert _local_adaptive_difficulty("beginner", 0.0) == "beginner"


# ---------- paste / interaction signals ----------

def test_parse_interaction_signals_strips_clipboard(app):
    from app.routes.interview import _parse_interaction_signals

    form = {
        "integrity_json": json.dumps({
            "paste_events": [{"timestamp_ms": 123, "clipboard": "SECRET", "clipboard_text": "SECRET"}],
            "paste_count": 1,
            "clipboard": "SECRET", "clipboard_text": "SECRET",
            "typing_detected": True,
        }),
    }
    sig = _parse_interaction_signals(form)
    assert sig["paste_count"] == 1
    assert "clipboard" not in sig and "clipboard_text" not in sig
    ev = sig["paste_events"][0]
    assert "clipboard" not in ev and "clipboard_text" not in ev
    assert ev["timestamp_ms"] == 123
