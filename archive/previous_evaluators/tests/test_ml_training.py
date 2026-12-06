"""Phase 4: training pipeline smoke tests on a small genuine labelled fixture.

Uses a subset of genuine records from the local Mohler ASAG dataset file when
available (ml_data/mohler_asag_raw_open_ended.jsonl, CC BY 4.0 source). These
tests validate pipeline behavior only and MUST NOT be treated as project
performance claims.
"""
import json
from pathlib import Path

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.ml.dataset_loader import load_and_prepare_dataset
from app.ml.train import DenseFriendlyPipeline, train_and_compare


def _fixture_dataset_path(tmp_path) -> Path:
    src = Path("ml_data/mohler_asag_raw_open_ended.jsonl")
    if not src.exists():
        pytest.skip("Genuine Mohler dataset not available locally for training smoke test")
    rows = []
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) >= 180:  # small genuine subset for fast pipeline validation
                break
    p = tmp_path / "fixture.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


def _fast_specs():
    tfidf = {"tfidf__ngram_range": [(1, 1)], "tfidf__min_df": [1], "tfidf__max_df": [1.0], "tfidf__sublinear_tf": [True], "tfidf__max_features": [1000]}
    return {
        "logistic_regression": {
            "estimator": Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))]),
            "param_grid": [{**tfidf, "clf__C": [1.0], "clf__solver": ["lbfgs"]}],
        },
        "linear_svm": {
            "estimator": Pipeline([("tfidf", TfidfVectorizer()), ("clf", LinearSVC(class_weight="balanced", random_state=42))]),
            "param_grid": [{**tfidf, "clf__C": [1.0], "clf__loss": ["squared_hinge"]}],
        },
        "random_forest": {
            "estimator": DenseFriendlyPipeline([
                ("tfidf", TfidfVectorizer(max_features=1000)),
                ("clf", RandomForestClassifier(n_estimators=20, max_depth=10, random_state=42, n_jobs=1)),
            ]),
            "param_grid": [{**tfidf, "tfidf__max_features": [1000], "clf__n_estimators": [20], "clf__max_depth": [10], "clf__min_samples_split": [2], "clf__min_samples_leaf": [1]}],
        },
    }


def test_training_smoke_all_models_and_artifacts(tmp_path):
    ds = _fixture_dataset_path(tmp_path)
    out = tmp_path / "artifacts"
    report = train_and_compare(ds, output_dir=out, cv_splits=2, model_specs=_fast_specs(), n_jobs=1)
    assert report["primary_metric"] == "f1_macro"
    assert len(report["comparison"]) == 3
    keys = {r["model_key"] for r in report["comparison"]}
    assert keys == {"logistic_regression", "linear_svm", "random_forest"}
    for r in report["comparison"]:
        for m in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"):
            assert 0.0 <= r[m] <= 1.0
        assert isinstance(r["confusion_matrix"], list)
    model_path = Path(report["artifacts"]["model_path"])
    meta_path = Path(report["artifacts"]["metadata_path"])
    assert model_path.exists() and meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["selection_metric"] == "f1_macro"
    assert meta["target_labels"]
    assert "dataset" in meta and meta["dataset"]["name"]
