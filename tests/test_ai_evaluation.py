"""Phase 3: AI answer evaluation (structured, evidence-based, mocked AI)."""
import json

import pytest

from app.ai.client import AIService
from app.ai.exceptions import AIValidationError
from app.ai.services.answer_eval import (
    AI_EVALUATOR_VERSION,
    WEIGHTS,
    compute_overall,
    evaluate_answer_ai,
    to_storage_fields,
    validate_ai_evaluation,
)
from app.services.evaluation_service import evaluate_submission
from tests.test_nvidia import FakeResponse, make_provider


GOOD_EVAL = {
    "overall_assessment": "The candidate correctly explains mutability but misses practical examples.",
    "scores": {
        "correctness": {"score": 5, "reason": "Correct technical distinction."},
        "relevance": {"score": 5, "reason": "Directly answers the question."},
        "completeness": {"score": 3, "reason": "No use cases mentioned."},
        "clarity": {"score": 4, "reason": "Clear and concise."},
        "practical_understanding": {"score": 2, "reason": "No practical example given."},
    },
    "strengths": ["Correctly identified mutability."],
    "improvements": ["Explain when to prefer each type."],
    "missing_concepts": ["use cases", "hashability"],
    "incorrect_statements": [],
    "key_concepts_demonstrated": ["mutability"],
    "evidence": [
        {"claim": "Correctly identified mutability", "dimension": "correctness",
         "quote": "A list can be changed after creation, whereas a tuple cannot be modified."}
    ],
    "improved_answer": "A list is mutable, so it can change after creation. A tuple is immutable, so it cannot change; tuples are often used for fixed data and can be dictionary keys when their contents are hashable.",
}

ANSWER = "A list can be changed after creation, whereas a tuple cannot be modified."


def completion(content):
    return FakeResponse({
        "model": "nvidia/nemotron-3.5-bolt-e4b",
        "choices": [{"message": {"role": "assistant", "content": content}}],
    })


def test_compute_overall_backend_weighted():
    scores = {k: 5.0 for k in WEIGHTS}
    assert compute_overall(scores) == 5.0
    scores = {k: 0.0 for k in WEIGHTS}
    assert compute_overall(scores) == 0.0
    scores = {"correctness": 4, "relevance": 5, "completeness": 3, "clarity": 4, "practical_understanding": 3}
    expected = round(sum(WEIGHTS[k] * scores[k] for k in WEIGHTS), 2)
    assert compute_overall(scores) == expected
    # model cannot force total: validator recomputes
    raw = dict(GOOD_EVAL, overall_assessment=GOOD_EVAL["overall_assessment"])
    raw_scores = json.loads(json.dumps(GOOD_EVAL["scores"]))
    validated = validate_ai_evaluation({"scores": raw_scores, "overall": 999, "strengths": ["s"], "improvements": ["i"]}, answer_text=ANSWER)
    assert 0 <= validated["overall"] <= 5
    assert validated["overall"] != 999


def test_validate_ai_evaluation_evidence_verified():
    v = validate_ai_evaluation(GOOD_EVAL, answer_text=ANSWER)
    assert v["evaluator_version"] == AI_EVALUATOR_VERSION
    assert v["scores"]["correctness"]["score"] == 5
    assert v["evidence"][0]["supported"] is True
    assert v["evidence"][0]["quote"] in ANSWER

    # fabricated quote -> downgraded, never invented
    bad = dict(GOOD_EVAL, evidence=[{"claim": "Said something", "dimension": "clarity", "quote": "THIS IS NOT IN THE ANSWER"}])
    v = validate_ai_evaluation(bad, answer_text=ANSWER)
    assert v["evidence"][0]["supported"] is False
    assert "quote" not in v["evidence"][0] or v["evidence"][0].get("quote") != "THIS IS NOT IN THE ANSWER"
    assert "note" in v["evidence"][0]


def test_validate_ai_evaluation_tolerates_missing_optional_fields():
    minimal = {"scores": {"correctness": 3, "relevance": 3, "completeness": 2, "clarity": 3, "practical_understanding": 2}}
    v = validate_ai_evaluation(minimal, answer_text=ANSWER)
    assert v["overall"] == compute_overall({k: v["scores"][k]["score"] for k in WEIGHTS})
    assert v["strengths"] and v["improvements"]
    assert v["missing_concepts"] == []
    assert v["incorrect_statements"] == []


def test_validate_ai_evaluation_rejects_invalid_shapes():
    with pytest.raises(AIValidationError):
        validate_ai_evaluation("not json", answer_text=ANSWER)
    with pytest.raises(AIValidationError):
        validate_ai_evaluation(None, answer_text=ANSWER)
    # list wrapper tolerated
    v = validate_ai_evaluation([GOOD_EVAL], answer_text=ANSWER)
    assert v["evaluator_version"] == AI_EVALUATOR_VERSION


def test_validate_ai_evaluation_clamps_scores_and_handles_alternative_formatting():
    raw = {
        "overall_assessment": "ok",
        "scores": {
            "correctness": {"score": 99, "reason": "x"},
            "relevance": {"score": -1, "reason": "x"},
            "completeness": {"score": "4", "reason": "x"},
            "clarity": {"score": None, "reason": ""},
            "practical_understanding": {"score": 3.7, "reason": "x"},
        },
        "strengths": ["s"], "improvements": ["i"],
    }
    v = validate_ai_evaluation(raw, answer_text=ANSWER)
    assert v["scores"]["correctness"]["score"] == 5.0
    assert v["scores"]["relevance"]["score"] == 0.0
    assert v["scores"]["completeness"]["score"] == 4.0
    assert v["scores"]["clarity"]["score"] == 0.0
    assert v["scores"]["practical_understanding"]["score"] == 3.7
    fenced = json.dumps(GOOD_EVAL)  # normal; parsing tolerance exercised via client/extract
    assert validate_ai_evaluation(json.loads(fenced), answer_text=ANSWER)["overall"] > 0


def test_evaluate_answer_ai_and_storage_mapping():
    service = AIService(provider=make_provider([completion(json.dumps(GOOD_EVAL))]))
    result = evaluate_answer_ai(
        service, question="What is the difference between a list and a tuple in Python?",
        answer_text=ANSWER, expected_concepts=["mutable", "immutable", "hashable"],
        category="technical", role="Python Developer", difficulty="standard",
    )
    assert result["evaluator_version"] == AI_EVALUATOR_VERSION
    assert result["scores"]["relevance"]["score"] == 5
    fields = to_storage_fields(result)
    assert fields["evaluator_version"] == AI_EVALUATOR_VERSION
    assert fields["correctness"] == 5
    assert fields["details"]["evidence"]


def test_evaluate_submission_falls_back_to_baseline():
    # unconfigured AI -> baseline
    r = evaluate_submission("Lists are mutable, tuples immutable.", ["mutable", "tuple"], ai_service=None)
    assert r["evaluator_version"] == "baseline_v1"
    # configured but AI fails -> baseline, never raises
    service = AIService(provider=make_provider([completion("not json")]))
    r = evaluate_submission("Lists are mutable, tuples immutable.", ["mutable"], question="Q",
                            ai_service=service)
    assert r["evaluator_version"] == "baseline_v1"
    assert r["overall"] >= 0
