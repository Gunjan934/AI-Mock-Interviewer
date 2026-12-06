"""Phase 4: integration with existing evaluation flow (baseline/AI preserved)."""
import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.ai.client import AIService
from app.ml.config import QUALITY_LABELS
from app.models.evaluation import AnswerEvaluation
from app.models.interview import CandidateAnswer, InterviewSession, SessionQuestion
from app.services.evaluation_service import evaluate_answer, evaluate_submission
from tests.conftest import login, register
from tests.test_nvidia import FakeResponse, make_provider
from tests.test_ai_evaluation import GOOD_EVAL, ANSWER


def _make_artifact(tmp_path):
    # Synthetic compatibility fixture (not a reused old artifact). It checks
    # that the Flask attachment logic works with any valid saved pipeline; the
    # active artifact is the LinearSVC pipeline from scripts/train_ml_evaluator.py.
    texts = [
        "Question: Q\nAnswer: Strong answer with clear explanation and examples.",
        "Question: Q\nAnswer: Good answer covering main points.",
        "Question: Q\nAnswer: Average answer with some gaps.",
        "Question: Q\nAnswer: Weak and short.",
        "Question: Q\nAnswer: Irrelevant.",
    ]
    y = ["Excellent", "Good", "Average", "Below Average", "Poor"]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(min_df=1)),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipe.fit(texts, y)
    model = tmp_path / "best_model.joblib"
    meta = tmp_path / "model_metadata.json"
    joblib.dump(pipe, model)
    meta.write_text(json.dumps({
        "model_name": "logistic_regression",
        "model_version": "ml_v1",
        "target_labels": QUALITY_LABELS,
        "text_representation": "Question: <question>\\nAnswer: <student_answer>",
        "dataset": {"name": "genuine-test-fixture", "license": "test-fixture"},
        "trained_at": "2026-01-01T00:00:00Z",
        "selection_metric": "f1_macro",
    }), encoding="utf-8")
    return str(model), str(meta)


def test_ml_disabled_preserves_phase3_behavior(app):
    with app.app_context():
        app.config["ML_ANSWER_EVALUATION_ENABLED"] = False
        r = evaluate_submission("Lists are mutable, tuples immutable.", ["mutable", "tuple"], question="Q", ai_service=None)
        assert r["evaluator_version"] == "baseline_v1"
        # baseline remains functional and unchanged in primary fields
        assert "ml_evaluation" not in (r.get("details") or {})


def test_ml_enabled_with_valid_model_attaches_separately(app, tmp_path):
    model, meta = _make_artifact(tmp_path)
    with app.app_context():
        app.config["ML_ANSWER_EVALUATION_ENABLED"] = True
        app.config["ML_MODEL_PATH"] = model
        app.config["ML_MODEL_METADATA_PATH"] = meta
        r = evaluate_submission("Lists are mutable, tuples immutable, and tuples can be hashable.", ["mutable", "tuple"], question="Explain list vs tuple", ai_service=None)
        assert r["evaluator_version"] == "baseline_v1"  # primary unchanged
        ml = (r.get("details") or {}).get("ml_evaluation")
        assert ml and ml.get("available") is True
        assert ml.get("evaluator_kind") == "ml_v1"
        assert ml.get("predicted_label") in QUALITY_LABELS


def test_ml_unavailable_does_not_break_baseline_or_ai(app):
    with app.app_context():
        app.config["ML_ANSWER_EVALUATION_ENABLED"] = True
        app.config["ML_MODEL_PATH"] = "missing.joblib"
        app.config["ML_MODEL_METADATA_PATH"] = "missing.json"
        r = evaluate_submission("Some answer", ["keyword"], question="Q", ai_service=None)
        assert r["evaluator_version"] == "baseline_v1"
        ml = (r.get("details") or {}).get("ml_evaluation")
        assert ml and ml.get("available") is False

        # AI path still works independently
        service = AIService(provider=make_provider([FakeResponse({
            "model": "m", "choices": [{"message": {"role": "assistant", "content": json.dumps(GOOD_EVAL)}}]
        })]))
        r2 = evaluate_submission(ANSWER, ["mutable"], question="Q", ai_service=service)
        assert r2.get("evaluator_version") == "ai_v1"
        ml2 = (r2.get("details") or {}).get("ml_evaluation")
        assert ml2 is not None and ml2.get("available") is False


def test_baseline_evaluator_preserved():
    r = evaluate_answer("Encapsulation and reusability are core OOP advantages.", ["encapsulation", "reusability"])
    assert r["evaluator_version"] == "baseline_v1"
    assert r["overall"] > 0
