"""Re-evaluate the saved TF-IDF + LinearSVC artifact on its held-out split.

Usage::

    .venv\\Scripts\\python.exe scripts\\evaluate_ml_evaluator.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ml.config import (  # noqa: E402
    ARTIFACT_DIR,
    DEFAULT_DATASET_PATH,
    METADATA_FILENAME,
    MODEL_FILENAME,
)
from app.ml.evaluate import evaluate_saved_model, format_metrics_table  # noqa: E402


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the saved LinearSVC answer evaluator.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--model", default=str(ARTIFACT_DIR / MODEL_FILENAME))
    parser.add_argument("--metadata", default=str(ARTIFACT_DIR / METADATA_FILENAME))
    args = parser.parse_args()

    dataset_path = _resolve(args.dataset)
    model_path = _resolve(args.model)
    metadata_path = _resolve(args.metadata)
    if not dataset_path.exists() or not model_path.exists():
        print("BLOCKED: dataset or model artifact not found. Train first with scripts/train_ml_evaluator.py")
        return 2

    report = evaluate_saved_model(
        model_path,
        dataset_path,
        metadata_path=metadata_path if metadata_path.exists() else None,
    )
    print("Held-out test metrics (question-group disjoint):")
    print(format_metrics_table(report["test_metrics"]))
    print("\nConfusion matrix (rows=true, cols=pred; labels in metadata target_labels order):")
    print(json.dumps(report["test_metrics"]["confusion_matrix"], indent=2))
    print(f"\nQuestion-group overlap: {report['split']['question_group_overlap']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
