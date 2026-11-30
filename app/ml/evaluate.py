"""Offline reporting helpers for the saved LinearSVC evaluator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from app.ml.config import QUALITY_LABELS
from app.ml.dataset_loader import load_and_prepare_dataset, split_dataset
from app.ml.train import RANDOM_STATE, evaluate_predictions


def evaluate_saved_model(
    model_path: str | Path,
    dataset_path: str | Path,
    *,
    metadata_path: str | Path | None = None,
    random_state: int = RANDOM_STATE,
    test_size: float = 0.2,
    val_size: float = 0.1,
) -> dict[str, Any]:
    """Re-evaluate a saved pipeline on the same held-out question-group split."""
    model_path = Path(model_path)
    dataset_path = Path(dataset_path)
    pipeline = joblib.load(model_path)
    df, ds_stats = load_and_prepare_dataset(dataset_path)
    _, _, test_df, split_info = split_dataset(
        df, test_size=test_size, val_size=val_size, random_state=random_state
    )
    y_pred = pipeline.predict(test_df["text"].tolist())
    metrics = evaluate_predictions(test_df["label"].tolist(), y_pred)
    report: dict[str, Any] = {
        "model_path": str(model_path),
        "dataset_path": str(dataset_path),
        "dataset": ds_stats,
        "split": split_info,
        "test_metrics": metrics,
    }
    if metadata_path:
        try:
            report["metadata"] = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        except OSError as exc:
            report["metadata_error"] = str(exc)
    return report


def format_metrics_table(metrics: dict[str, Any]) -> str:
    """Printable summary of the core held-out test metrics."""
    keys = [
        ("accuracy", "Accuracy"),
        ("precision_macro", "Precision (macro)"),
        ("recall_macro", "Recall (macro)"),
        ("f1_macro", "F1 (macro)"),
        ("f1_weighted", "F1 (weighted)"),
    ]
    return "\n".join(f"  {label:<18}: {float(metrics.get(key, 0.0)):.4f}" for key, label in keys)


def format_comparison_table(results: list[dict[str, Any]]) -> str:
    """Compatibility helper for a list of tuning/selection result rows."""
    headers = ["#", "Params", "Validation F1 (macro)", "Validation accuracy"]
    rows = [[
        str(r.get("candidate_index", "")),
        json.dumps(r.get("params", {}), sort_keys=True),
        f"{float(r.get('validation_f1_macro', 0.0)):.4f}",
        f"{float(r.get('validation_accuracy', 0.0)):.4f}",
    ] for r in results]
    table = [headers, ["-" * len(h) for h in headers]] + rows
    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]
    return "\n".join(
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for row in table
    )
