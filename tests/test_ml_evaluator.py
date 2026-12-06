"""Tests for loading the fresh evaluator and predicting unseen answers."""
from __future__ import annotations

import json

import joblib
import pytest
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.ml.config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    QUALITY_LABELS,
    SCORE_TO_LABEL_RANGES,
)
from app.ml.dataset_loader import split_dataset, validate_and_prepare
from app.ml.model_registry import ModelArtifactError, load_model_artifact
from app.ml.predictor import MLPredictor, clear_predictor_cache, predict_answer_quality
from app.ml.train import train_ml_evaluator


@pytest.fixture(scope="module")
def real_artifact(tmp_path_factory):
    """Train a small fresh artifact from the genuine dataset once per module."""
    if not DEFAULT_DATASET_PATH.exists():
        pytest.skip("Genuine Mohler dataset not available locally")
    out = tmp_path_factory.mktemp("ml_evaluator_runtime")
    train_ml_evaluator(
        DEFAULT_DATASET_PATH,
        out,
        param_candidates=[{"tfidf__ngram_range": (1, 1), "clf__C": 0.1}],
    )
    return out


def test_default_config_points_to_new_artifact_directory():
    assert DEFAULT_MODEL_PATH.name == "linear_svc_model.joblib"
    assert DEFAULT_METADATA_PATH.name == "model_metadata.json"
    assert "ml_evaluator" in DEFAULT_MODEL_PATH.parts
    assert "answer_evaluator" not in DEFAULT_MODEL_PATH.parts
    assert "ann_evaluator" not in str(DEFAULT_MODEL_PATH)


def test_saved_pipeline_loads_and_predicts_unseen_answer(real_artifact):
    loaded = load_model_artifact(
        real_artifact / "linear_svc_model.joblib",
        real_artifact / "model_metadata.json",
    )
    assert isinstance(loaded.pipeline, Pipeline)
    assert isinstance(loaded.pipeline.named_steps["clf"], LinearSVC)

    pred = MLPredictor(
        real_artifact / "linear_svc_model.joblib",
        real_artifact / "model_metadata.json",
    )
    out = pred.predict(
        question="Explain how garbage collection works in a managed runtime.",
        answer_text=(
            "A garbage collector automatically reclaims objects that are no longer "
            "reachable from the roots, using tracing and generational hypotheses."
        ),
    )
    assert out["available"] is True
    assert out["predicted_label"] in QUALITY_LABELS
    assert out["evaluator_kind"] == "ml_v1"
    assert out["model_name"] == "linear_svc"
    assert out["confidence"] is None  # no fabricated probability for LinearSVC
    assert "not" in out["confidence_note"].lower()


def test_empty_and_non_text_answers_are_rejected(real_artifact):
    pred = MLPredictor(
        real_artifact / "linear_svc_model.joblib",
        real_artifact / "model_metadata.json",
    )
    for bad in ("", "   ", "\n\t", None):
        with pytest.raises(ValueError):
            pred.predict(question="Q", answer_text=bad)


def test_predict_answer_quality_requires_paths():
    clear_predictor_cache()
    with pytest.raises(ModelArtifactError):
        predict_answer_quality(question="Q", answer_text="A", model_path=None, metadata_path=None)


def test_label_mapping_is_consistent_with_metadata(real_artifact):
    meta = json.loads((real_artifact / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["target_labels"] == QUALITY_LABELS
    assert meta["label_mapping"]["Poor"]["score_range"] == SCORE_TO_LABEL_RANGES["Poor"]
    assert meta["label_mapping"]["Excellent"]["order"] == len(QUALITY_LABELS) - 1


def test_split_reports_records_and_groups_and_never_leaks_questions():
    if not DEFAULT_DATASET_PATH.exists():
        pytest.skip("Genuine Mohler dataset not available locally")
    from app.ml.dataset_loader import load_records

    df, _ = validate_and_prepare(load_records(DEFAULT_DATASET_PATH))
    train, val, test, info = split_dataset(df)
    for name, part in (("train", train), ("val", val), ("test", test)):
        assert info["sizes"][name] == len(part)
        assert info["question_groups"][name] == part["question_group"].nunique()
    assert info["question_group_overlap"] == {"train_test": 0, "train_val": 0, "val_test": 0}
    assert sum(info["sizes"].values()) == len(df)
