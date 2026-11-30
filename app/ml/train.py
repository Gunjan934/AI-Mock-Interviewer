"""Offline training and evaluation for the fresh TF-IDF + LinearSVC evaluator.

Design goals:

* One model family only: a scikit-learn ``Pipeline`` of ``TfidfVectorizer`` and
  ``LinearSVC``. TF-IDF is fitted on the training split only.
* Question-group-disjoint train/validation/test splits (see
  :mod:`app.ml.dataset_loader`). The test split is touched **once**, after
  model selection, for final reporting.
* Small, readable hyperparameter search evaluated on validation data only.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")  # headless artifact generation
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from app.ml.config import (  # noqa: E402
    ARTIFACT_DIR,
    DEFAULT_DATASET_PATH,
    METADATA_FILENAME,
    MODEL_FILENAME,
    QUALITY_LABELS,
    SCORE_TO_LABEL_RANGES,
    TEXT_REPRESENTATION,
)
from app.ml.dataset_loader import load_and_prepare_dataset, split_dataset  # noqa: E402

RANDOM_STATE = 42
PRIMARY_METRIC = "f1_macro"

# Starting TF-IDF configuration from the project specification.
TFIDF_CONFIG: dict[str, Any] = {
    "max_features": 5000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.9,
    "sublinear_tf": True,
}

# LinearSVC settings that are fixed across candidates.
LINEAR_SVC_CONFIG: dict[str, Any] = {
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "max_iter": 10000,
    "dual": "auto",
}

# A deliberately small grid. Unigram+bigram is the default; a unigram-only
# candidate is included as a simple comparison. C is tuned on validation data.
PARAM_CANDIDATES: list[dict[str, Any]] = [
    {"tfidf__ngram_range": (1, 2), "clf__C": 0.1},
    {"tfidf__ngram_range": (1, 2), "clf__C": 0.5},
    {"tfidf__ngram_range": (1, 2), "clf__C": 1.0},
    {"tfidf__ngram_range": (1, 2), "clf__C": 2.0},
    {"tfidf__ngram_range": (1, 1), "clf__C": 1.0},
]

MINORITY_LABELS = ["Poor", "Below Average", "Average"]


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def build_pipeline(*, random_state: int = RANDOM_STATE) -> Pipeline:
    """Create the unfitted TF-IDF + LinearSVC pipeline."""
    svc_config = dict(LINEAR_SVC_CONFIG, random_state=random_state)
    return Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_CONFIG)),
        ("clf", LinearSVC(**svc_config)),
    ])


def evaluate_predictions(y_true, y_pred, labels: list[str] | None = None) -> dict[str, Any]:
    """Compute the standard metric bundle used by training and evaluation."""
    labels = list(labels or QUALITY_LABELS)
    pred_counts = Counter(str(p) for p in y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "support": int(len(y_true)),
        "predicted_label_distribution": {lab: int(pred_counts.get(lab, 0)) for lab in labels},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, zero_division=0, output_dict=True
        ),
    }


def _majority_class_baseline(y_train, y_test) -> dict[str, Any]:
    """Honest reference point: always predict the most frequent training label."""
    majority = Counter(y_train).most_common(1)[0][0]
    dummy = [majority] * len(y_test)
    return {
        "strategy": "always_predict_majority_training_class",
        "majority_class": majority,
        "metrics": {
            "accuracy": float(accuracy_score(y_test, dummy)),
            "precision_macro": float(precision_score(y_test, dummy, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, dummy, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, dummy, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_test, dummy, average="weighted", zero_division=0)),
        },
        "note": (
            "Comparison reference only. The project's keyword baseline cannot be "
            "applied to this dataset because it has no per-question keyword lists."
        ),
    }


def _excellent_bias_check(y_true, y_pred, report: dict[str, Any]) -> dict[str, Any]:
    """Check the specific risk that the classifier collapses onto Excellent."""
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    n = max(1, len(y_true))
    true_share = true_counts.get("Excellent", 0) / n
    pred_share = pred_counts.get("Excellent", 0) / n
    cr = report["classification_report"]
    excellent_recall = float(cr.get("Excellent", {}).get("recall", 0.0))
    minority_recall = float(np.mean([
        cr.get(lab, {}).get("recall", 0.0) for lab in MINORITY_LABELS
    ]))
    minority_f1 = float(np.mean([
        cr.get(lab, {}).get("f1-score", 0.0) for lab in MINORITY_LABELS
    ]))
    over_predicts = bool(pred_share > true_share)
    recall_gap = excellent_recall - minority_recall
    biased = bool(over_predicts and recall_gap > 0.15)
    return {
        "true_excellent_share": round(true_share, 4),
        "predicted_excellent_share": round(pred_share, 4),
        "over_predicts_excellent": over_predicts,
        "excellent_recall": round(excellent_recall, 4),
        "mean_minority_recall": round(minority_recall, 4),
        "excellent_minus_minority_recall_gap": round(recall_gap, 4),
        "mean_minority_f1": round(minority_f1, 4),
        "minority_labels_checked": MINORITY_LABELS,
        "bias_toward_excellent_detected": biased,
        "verdict": (
            "Bias detected: the model predicts Excellent more often than it occurs "
            "in the test data and recognises it far better than the minority classes. "
            "Do not treat overall accuracy as evidence of a good evaluator."
            if biased else
            "No combined over-prediction/recall gap detected on this split; still "
            "inspect per-class recall and support before drawing conclusions."
        ),
    }


def _save_confusion_matrix(y_true, y_pred, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=QUALITY_LABELS)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=QUALITY_LABELS, yticklabels=QUALITY_LABELS, ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("TF-IDF + LinearSVC — held-out test confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def train_ml_evaluator(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    output_dir: str | Path | None = None,
    *,
    random_state: int = RANDOM_STATE,
    test_size: float = 0.2,
    val_size: float = 0.1,
    param_candidates: list[dict[str, Any]] | None = None,
    save_plot: bool = True,
) -> dict[str, Any]:
    """Train, select, evaluate and persist the TF-IDF + LinearSVC evaluator.

    Tuning uses only the training and validation splits; the held-out test split
    is evaluated exactly once, after the configuration is fixed.
    """
    out_dir = Path(output_dir) if output_dir else ARTIFACT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    df, ds_stats = load_and_prepare_dataset(dataset_path)
    train_df, val_df, test_df, split_info = split_dataset(
        df, test_size=test_size, val_size=val_size, random_state=random_state
    )

    X_train, y_train = train_df["text"].tolist(), train_df["label"].tolist()
    X_val, y_val = val_df["text"].tolist(), val_df["label"].tolist()
    X_test, y_test = test_df["text"].tolist(), test_df["label"].tolist()
    if not X_val:
        raise ValueError("Validation split is empty; cannot tune the model.")
    if not X_test:
        raise ValueError("Test split is empty; cannot evaluate the model.")

    candidates = param_candidates if param_candidates is not None else PARAM_CANDIDATES
    validation_results: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        print(f"[train] candidate {index + 1}/{len(candidates)}: {candidate}", flush=True)
        pipe = build_pipeline(random_state=random_state)
        pipe.set_params(**candidate)
        started = time.perf_counter()
        pipe.fit(X_train, y_train)  # TF-IDF fitted on TRAIN ONLY
        fit_seconds = time.perf_counter() - started
        val_metrics = evaluate_predictions(y_val, pipe.predict(X_val))
        validation_results.append({
            "candidate_index": index,
            "params": dict(candidate),
            "validation_f1_macro": val_metrics["f1_macro"],
            "validation_accuracy": val_metrics["accuracy"],
            "fit_seconds": round(fit_seconds, 4),
        })
        print(
            f"[train]   validation macro-F1={val_metrics['f1_macro']:.4f} "
            f"accuracy={val_metrics['accuracy']:.4f}",
            flush=True,
        )

    # First candidate wins ties, favouring the smallest C / stable default.
    best = max(
        validation_results,
        key=lambda r: (r["validation_f1_macro"], -r["candidate_index"]),
    )

    final_model = build_pipeline(random_state=random_state)
    final_model.set_params(**best["params"])
    final_model.fit(X_train, y_train)

    train_metrics = evaluate_predictions(y_train, final_model.predict(X_train))
    val_metrics = evaluate_predictions(y_val, final_model.predict(X_val))
    y_test_pred = final_model.predict(X_test)
    test_metrics = evaluate_predictions(y_test, y_test_pred)
    report_dict = classification_report(
        y_test, y_test_pred, labels=QUALITY_LABELS, zero_division=0, output_dict=True
    )
    bias_check = _excellent_bias_check(y_test, y_test_pred, test_metrics)
    baseline_comparison = _majority_class_baseline(y_train, y_test)

    model_path = out_dir / MODEL_FILENAME
    metadata_path = out_dir / METADATA_FILENAME
    metrics_path = out_dir / "metrics.json"
    report_path = out_dir / "classification_report.json"
    cm_path = out_dir / "confusion_matrix.png"

    joblib.dump(final_model, model_path)
    if save_plot:
        _save_confusion_matrix(y_test, y_test_pred, cm_path)

    metadata: dict[str, Any] = {
        "model_name": "linear_svc",
        "model_version": "ml_linear_svc_v1",
        "evaluator_kind": "ml_v1",
        "target_labels": QUALITY_LABELS,
        "label_mapping": {
            lab: {"order": i, "score_range": SCORE_TO_LABEL_RANGES[lab]}
            for i, lab in enumerate(QUALITY_LABELS)
        },
        "score_to_label_mapping": {
            **SCORE_TO_LABEL_RANGES,
            "note": "Ordinal labels derived from score_avg; numeric scores preserved in the dataset.",
        },
        "text_representation": TEXT_REPRESENTATION,
        "dataset": {
            "name": "Mohler ASAG (nkazi/MohlerASAG, raw/open_ended)",
            "source": "https://huggingface.co/datasets/nkazi/MohlerASAG",
            "license": "CC BY 4.0",
            "path": str(dataset_path),
            "fingerprint_sha256": ds_stats.get("dataset_fingerprint_sha256"),
            "records_loaded": ds_stats.get("records_loaded"),
            "records_after_validation": ds_stats.get("records_after_validation"),
            "label_distribution": ds_stats.get("label_distribution_ordered"),
            "split": split_info,
        },
        "trained_at": _now_iso(),
        "selection_metric": PRIMARY_METRIC,
        "selection_basis": (
            "Highest macro-F1 on the question-group-disjoint validation split. "
            "TF-IDF was fitted on training text only; the test split was not used "
            "for fitting, preprocessing choices or tuning."
        ),
        "tfidf_config": TFIDF_CONFIG,
        "linear_svc_config": LINEAR_SVC_CONFIG,
        "best_params": best["params"],
        "validation_results": validation_results,
        "test_metrics": test_metrics,
        "confidence_note": (
            "LinearSVC does not output calibrated probabilities; confidence is "
            "intentionally not reported."
        ),
        "artifacts": {
            "model_path": str(model_path),
            "metadata_path": str(metadata_path),
            "metrics_path": str(metrics_path),
            "classification_report_path": str(report_path),
            "confusion_matrix_path": str(cm_path) if save_plot else None,
        },
        "random_state": random_state,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    metrics: dict[str, Any] = {
        "dataset": ds_stats,
        "split": split_info,
        "primary_metric": PRIMARY_METRIC,
        "selection": {
            "best_candidate_index": best["candidate_index"],
            "best_params": best["params"],
            "validation_f1_macro": best["validation_f1_macro"],
            "validation_results": validation_results,
        },
        "train_metrics_in_sample": train_metrics,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "baseline_comparison": baseline_comparison,
        "excellent_bias_check": bias_check,
        "trained_at": metadata["trained_at"],
        "random_state": random_state,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(json.dumps(report_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "model": final_model,
        "dataset": ds_stats,
        "split": split_info,
        "validation_results": validation_results,
        "best": best,
        "train_metrics": train_metrics,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "classification_report": report_dict,
        "bias_check": bias_check,
        "baseline_comparison": baseline_comparison,
        "artifacts": metadata["artifacts"],
    }
