"""Phase 4: ML predictor/model-registry tests."""
import json

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.ml.config import QUALITY_LABELS
from app.ml.model_registry import ModelArtifactError, load_model_artifact
from app.ml.predictor import MLPredictor, predict_answer_quality


def _train_tiny_model(path, meta_path):
    # Synthetic tiny pipeline used ONLY to verify that loading/inference are
    # estimator-agnostic. The active evaluator is the LinearSVC artifact built
    # by scripts/train_ml_evaluator.py; no old trained model is reused here.
    texts = [
        "Question: What is OOP?\nAnswer: Encapsulation and reusability are key advantages with clear examples.",
        "Question: What is OOP?\nAnswer: It helps with abstraction and code reuse.",
        "Question: What is OOP?\nAnswer: Classes and objects are used.",
        "Question: What is OOP?\nAnswer: It is programming maybe.",
        "Question: What is OOP?\nAnswer: I do not know.",
    ]
    y = ["Excellent", "Good", "Average", "Below Average", "Poor"]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=1)),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipe.fit(texts, y)
    joblib.dump(pipe, path)
    meta = {
        "model_name": "logistic_regression",
        "model_version": "ml_v1_test",
        "target_labels": QUALITY_LABELS,
        "text_representation": "Question: <question>\\nAnswer: <student_answer>",
        "dataset": {"name": "test-fixture"},
        "trained_at": "2026-01-01T00:00:00Z",
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")


def test_predictor_valid_input_and_output_format(tmp_path):
    model = tmp_path / "m.joblib"
    meta = tmp_path / "m.json"
    _train_tiny_model(model, meta)
    pred = MLPredictor(model, meta)
    out = pred.predict(question="What is OOP?", answer_text="It provides abstraction and reuse of code.")
    assert out["available"] is True
    assert out["predicted_label"] in QUALITY_LABELS
    assert out["model_name"] == "logistic_regression"
    assert out["model_version"] == "ml_v1_test"
    assert out["evaluator_kind"] == "ml_v1"
    assert set(out["target_labels"]) == set(QUALITY_LABELS)


def test_predictor_rejects_empty_answer(tmp_path):
    model = tmp_path / "m.joblib"
    meta = tmp_path / "m.json"
    _train_tiny_model(model, meta)
    pred = MLPredictor(model, meta)
    with pytest.raises(ValueError):
        pred.predict(question="Q", answer_text="   ")


def test_predictor_missing_model_and_invalid_artifact(tmp_path):
    pred = MLPredictor(tmp_path / "missing.joblib", tmp_path / "missing.json")
    assert pred.available is False
    with pytest.raises(ModelArtifactError):
        pred.predict(question="Q", answer_text="A")

    bad = tmp_path / "bad.joblib"
    bad.write_text("not a model", encoding="utf-8")
    meta = tmp_path / "bad.json"
    meta.write_text(json.dumps({
        "model_name": "x", "model_version": "1", "target_labels": QUALITY_LABELS,
        "text_representation": "x", "dataset": {}, "trained_at": "x"
    }), encoding="utf-8")
    with pytest.raises(ModelArtifactError):
        load_model_artifact(bad, meta)


def test_predictor_incompatible_metadata_labels(tmp_path):
    model = tmp_path / "m.joblib"
    meta = tmp_path / "m.json"
    _train_tiny_model(model, meta)
    meta.write_text(json.dumps({
        "model_name": "x", "model_version": "1", "target_labels": ["A", "B"],
        "text_representation": "x", "dataset": {}, "trained_at": "x"
    }), encoding="utf-8")
    with pytest.raises(ModelArtifactError):
        load_model_artifact(model, meta)


def test_predict_answer_quality_requires_configured_paths():
    with pytest.raises(ModelArtifactError):
        predict_answer_quality(question="Q", answer_text="A", model_path=None, metadata_path=None)
