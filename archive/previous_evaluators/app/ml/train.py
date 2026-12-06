"""Offline training, cross-validation, tuning, and comparison for Phase 4 ML."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.ml.config import BASE_DIR, QUALITY_LABELS, score_to_label
from app.ml.dataset_loader import load_and_prepare_dataset, split_dataset


RANDOM_STATE = 42
PRIMARY_METRIC = "f1_macro"


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def build_model_specs() -> dict[str, dict[str, Any]]:
    """Reasonable, reproducible search spaces for sparse TF-IDF text classification.

    Grids are intentionally bounded for tractable runtime on ~2.3k records while
    still comparing unigram vs unigram+bigram TF-IDF and tuning key
    hyperparameters for all three required model families. Tuning runs inside CV
    on the training split only (pipeline prevents leakage).
    """
    tfidf_common = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2],
        "tfidf__max_df": [0.9, 1.0],
        "tfidf__sublinear_tf": [True],
        "tfidf__max_features": [5000, 12000],
    }

    return {
        "logistic_regression": {
            "estimator": Pipeline([
                ("tfidf", TfidfVectorizer()),
                ("clf", LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )),
            ]),
            "param_grid": [
                # lbfgs: robust multinomial solver for this multiclass TF-IDF task.
                # saga was evaluated but removed from the final grid after repeated
                # non-convergence warnings/long runtimes on this dataset; lbfgs
                # converges reliably with the configured iterations.
                {**tfidf_common, "clf__C": [0.5, 1.0, 2.0], "clf__solver": ["lbfgs"]},
            ],
        },
        "linear_svm": {
            "estimator": Pipeline([
                ("tfidf", TfidfVectorizer()),
                ("clf", LinearSVC(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    max_iter=5000,
                )),
            ]),
            "param_grid": [
                {**tfidf_common, "clf__C": [0.25, 0.5, 1.0, 2.0], "clf__loss": ["squared_hinge"]},
            ],
        },
        "random_forest": {
            # RF on dense TF-IDF can be expensive; keep feature sizes/depth moderate.
            "estimator": Pipeline([
                ("tfidf", TfidfVectorizer(max_features=5000)),
                ("clf", RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=1,  # outer CV controls parallelism
                    class_weight="balanced_subsample",
                )),
            ]),
            "param_grid": [
                {
                    "tfidf__ngram_range": [(1, 1), (1, 2)],
                    "tfidf__min_df": [1, 2],
                    "tfidf__max_df": [0.9],
                    "tfidf__sublinear_tf": [True],
                    "tfidf__max_features": [3000, 6000],
                    "clf__n_estimators": [200, 400],
                    "clf__max_depth": [None, 25],
                    "clf__min_samples_split": [2, 5],
                    "clf__min_samples_leaf": [1, 2],
                }
            ],
        },
    }


def _to_dense_if_needed(pipeline: Pipeline, X):
    # RandomForest in sklearn does not accept sparse in some cases consistently across versions;
    # convert only when estimator requires dense.
    clf = pipeline.named_steps.get("clf")
    if isinstance(clf, RandomForestClassifier):
        return X.toarray() if hasattr(X, "toarray") else X
    return X


class DenseFriendlyPipeline(Pipeline):
    """Pipeline that densifies TF-IDF output for tree models when needed."""

    def fit(self, X, y=None, **fit_params):
        # fit normally; vectorizer inside pipeline
        return super().fit(X, y, **fit_params)

    def _transform_for_clf(self, X):
        Xt = X
        # apply all but last step
        for name, transform in self.steps[:-1]:
            Xt = transform.transform(Xt)
        Xt = _to_dense_if_needed(self, Xt)
        return Xt

    def predict(self, X, **predict_params):
        Xt = self._transform_for_clf(X)
        return self.steps[-1][1].predict(Xt, **predict_params)

    def predict_proba(self, X):
        Xt = self._transform_for_clf(X)
        return self.steps[-1][1].predict_proba(Xt)


def _wrap_if_rf(name: str, pipe: Pipeline) -> Pipeline:
    if name == "random_forest":
        return DenseFriendlyPipeline(pipe.steps)
    return pipe


def evaluate_predictions(y_true, y_pred, labels=None) -> dict[str, Any]:
    labels = list(labels or QUALITY_LABELS)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True),
    }


def train_and_compare(
    dataset_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    random_state: int = RANDOM_STATE,
    cv_splits: int = 5,
    model_specs: dict[str, dict[str, Any]] | None = None,
    n_jobs: int = 1,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    out_dir = Path(output_dir) if output_dir else (BASE_DIR / "ml_artifacts" / "answer_evaluator")
    out_dir.mkdir(parents=True, exist_ok=True)

    df, ds_stats = load_and_prepare_dataset(dataset_path)
    train_df, val_df, test_df, split_info = split_dataset(df, random_state=random_state)
    # Use train+val for final fit after model selection? No: select by CV on train (or train split),
    # report final on held-out test. We'll CV/tune on train_df and keep test untouched.
    X_train = train_df["text"].tolist()
    y_train = train_df["label"].tolist()
    X_test = test_df["text"].tolist()
    y_test = test_df["label"].tolist()

    specs = model_specs or build_model_specs()
    comparison = []
    best_overall = None
    best_score = -1.0

    from sklearn.model_selection import KFold
    min_class = int(min(pd.Series(y_train).value_counts())) if y_train else 0
    if min_class >= 2:
        n_splits = max(2, min(cv_splits, min_class))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    else:
        n_splits = max(2, min(cv_splits, len(y_train))) if len(y_train) >= 2 else 2
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for name, spec in specs.items():
        print(f"[train] {name}: CV/tuning...", flush=True)
        pipe = _wrap_if_rf(name, spec["estimator"])
        grid = GridSearchCV(
            pipe,
            param_grid=spec["param_grid"],
            scoring=PRIMARY_METRIC,
            cv=cv,
            n_jobs=n_jobs,
            refit=True,
            error_score="raise",
        )
        t0 = time.perf_counter()
        grid.fit(X_train, y_train)
        train_duration = time.perf_counter() - t0
        best_est = grid.best_estimator_
        cv_best = float(grid.best_score_)

        t1 = time.perf_counter()
        y_pred = best_est.predict(X_test)
        pred_duration = time.perf_counter() - t1
        metrics = evaluate_predictions(y_test, y_pred, labels=QUALITY_LABELS)

        # probability support
        proba_supported = hasattr(best_est, "predict_proba")
        if not proba_supported and hasattr(best_est, "named_steps"):
            proba_supported = hasattr(best_est.named_steps.get("clf"), "predict_proba")

        result = {
            "model_key": name,
            "model_name": name.replace("_", " ").title(),
            "best_params": grid.best_params_,
            "cv_best_f1_macro": cv_best,
            "cv_folds": n_splits,
            "train_duration_seconds": round(train_duration, 4),
            "test_prediction_seconds": round(pred_duration, 6),
            "test_samples": len(X_test),
            "predict_proba_supported": bool(proba_supported),
            **metrics,
        }
        comparison.append(result)

        sel = cv_best  # selection based on CV, not training/test accuracy
        if sel > best_score:
            best_score = sel
            best_overall = {
                "name": name,
                "estimator": best_est,
                "result": result,
            }

    if best_overall is None:
        raise RuntimeError("No model was successfully trained.")

    # Save best model and metadata
    model_path = out_dir / "best_model.joblib"
    metadata_path = out_dir / "model_metadata.json"
    joblib.dump(best_overall["estimator"], model_path)

    metadata = {
        "model_name": best_overall["name"],
        "model_version": "ml_v1",
        "target_labels": QUALITY_LABELS,
        "label_mapping": {lab: {"order": i} for i, lab in enumerate(QUALITY_LABELS)},
        "score_to_label_mapping": {
            "Poor": "[0.0,1.0)",
            "Below Average": "[1.0,2.0)",
            "Average": "[2.0,3.0)",
            "Good": "[3.0,4.0)",
            "Excellent": "[4.0,5.0]",
            "note": "Original numeric score_avg preserved in dataset; labels derived deterministically.",
        },
        "text_representation": "Question: <question>\\nAnswer: <student_answer>",
        "dataset": {
            "name": "Mohler ASAG (nkazi/MohlerASAG, raw/open_ended)",
            "source": "https://huggingface.co/datasets/nkazi/MohlerASAG",
            "license": "CC BY 4.0",
            "path": str(dataset_path),
            "fingerprint_sha256": ds_stats.get("dataset_fingerprint_sha256"),
            "records_after_validation": ds_stats.get("records_after_validation"),
            "label_distribution": ds_stats.get("label_distribution_ordered"),
            "split": split_info,
        },
        "trained_at": _now_iso(),
        "selection_metric": PRIMARY_METRIC,
        "selection_basis": "Cross-validation f1_macro on training split (held-out test used only for final reporting).",
        "comparison": [{k: v for k, v in r.items() if k != "classification_report" or True} for r in comparison],
        "best_model": best_overall["result"],
        "random_state": random_state,
        "cv_folds": n_splits,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "dataset": ds_stats,
        "split": split_info,
        "primary_metric": PRIMARY_METRIC,
        "comparison": comparison,
        "best_model": best_overall["result"],
        "artifacts": {"model_path": str(model_path), "metadata_path": str(metadata_path)},
    }
    report_path = out_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
