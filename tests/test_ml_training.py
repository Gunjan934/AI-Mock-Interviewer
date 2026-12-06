"""Training tests for the fresh TF-IDF + LinearSVC answer evaluator.

Uses the genuine Mohler ASAG dataset (CC BY 4.0) when available. These tests
validate pipeline behaviour and artifacts, not project performance claims.
"""
import json
from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.ml.config import DEFAULT_DATASET_PATH, QUALITY_LABELS
from app.ml.train import TFIDF_CONFIG, train_ml_evaluator


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    dataset = Path(DEFAULT_DATASET_PATH)
    if not dataset.exists():
        pytest.skip("Genuine Mohler dataset not available locally for training test")
    out = tmp_path_factory.mktemp("ml_evaluator_artifacts")
    report = train_ml_evaluator(
        dataset,
        out,
        param_candidates=[{"tfidf__ngram_range": (1, 1), "clf__C": 1.0}],
    )
    return report, out


def test_training_saves_new_linear_svc_pipeline_and_artifacts(trained):
    report, out = trained
    expected = [
        "linear_svc_model.joblib",
        "model_metadata.json",
        "metrics.json",
        "classification_report.json",
        "confusion_matrix.png",
    ]
    for name in expected:
        assert (out / name).exists(), f"missing artifact: {name}"

    model = joblib.load(out / "linear_svc_model.joblib")
    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["tfidf"], TfidfVectorizer)
    assert isinstance(model.named_steps["clf"], LinearSVC)
    assert set(str(c) for c in model.classes_) == set(QUALITY_LABELS)
    assert model.named_steps["tfidf"].vocabulary_  # fitted on training text
    assert model.named_steps["clf"].class_weight == "balanced"

    meta = json.loads((out / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["model_name"] == "linear_svc"
    assert meta["model_version"] == "ml_linear_svc_v1"
    assert meta["evaluator_kind"] == "ml_v1"
    assert meta["target_labels"] == QUALITY_LABELS
    assert meta["tfidf_config"] == {
        **{k: v for k, v in TFIDF_CONFIG.items() if k != "ngram_range"},
        "ngram_range": list(TFIDF_CONFIG["ngram_range"]),  # JSON serialises tuples as lists
    }
    assert meta["best_params"] == {"tfidf__ngram_range": [1, 1], "clf__C": 1.0}


def test_metrics_and_report_are_complete(trained):
    _, out = trained
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    test = metrics["test_metrics"]
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"):
        assert 0.0 <= test[key] <= 1.0
    assert len(test["confusion_matrix"]) == len(QUALITY_LABELS)
    assert "excellent_bias_check" in metrics
    assert "baseline_comparison" in metrics
    assert metrics["split"]["question_group_overlap"] == {
        "train_test": 0, "train_val": 0, "val_test": 0
    }

    cr = json.loads((out / "classification_report.json").read_text(encoding="utf-8"))
    for label in QUALITY_LABELS:
        assert label in cr
