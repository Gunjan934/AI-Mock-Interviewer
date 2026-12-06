"""Offline evaluation/reporting utilities for Phase 4 ML artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from app.ml.config import QUALITY_LABELS
from app.ml.dataset_loader import load_and_prepare_dataset, split_dataset
from app.ml.train import evaluate_predictions, RANDOM_STATE


def evaluate_saved_model(
    model_path: str | Path,
    dataset_path: str | Path,
    *,
    metadata_path: str | Path | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    model_path = Path(model_path)
    dataset_path = Path(dataset_path)
    pipeline = joblib.load(model_path)
    df, ds_stats = load_and_prepare_dataset(dataset_path)
    _, _, test_df, split_info = split_dataset(df, random_state=random_state)
    X_test = test_df["text"].tolist()
    y_test = test_df["label"].tolist()
    y_pred = pipeline.predict(X_test)
    metrics = evaluate_predictions(y_test, y_pred, labels=QUALITY_LABELS)
    report = {
        "model_path": str(model_path),
        "dataset_path": str(dataset_path),
        "dataset": ds_stats,
        "split": split_info,
        "test_metrics": metrics,
    }
    if metadata_path:
        try:
            report["metadata"] = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        except Exception as e:
            report["metadata_error"] = str(e)
    return report


def format_comparison_table(comparison: list[dict[str, Any]]) -> str:
    headers = ["Model", "Accuracy", "Precision", "Recall", "Macro F1", "Weighted F1", "CV F1 (macro)"]
    rows = [headers]
    for r in comparison:
        rows.append([
            r.get("model_name", r.get("model_key", "")),
            f"{r.get('accuracy', 0):.4f}",
            f"{r.get('precision_macro', 0):.4f}",
            f"{r.get('recall_macro', 0):.4f}",
            f"{r.get('f1_macro', 0):.4f}",
            f"{r.get('f1_weighted', 0):.4f}",
            f"{r.get('cv_best_f1_macro', 0):.4f}",
        ])
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(headers))]
    def fmt(row):
        return "| " + " | ".join(str(row[i]).ljust(widths[i]) for i in range(len(headers))) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    return "\n".join([fmt(rows[0]), sep] + [fmt(r) for r in rows[1:]])
