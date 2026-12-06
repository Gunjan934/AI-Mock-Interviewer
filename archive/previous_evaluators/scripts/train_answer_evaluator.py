"""Train and compare Phase 4 ML answer-evaluation models.

Usage:
  .venv\\Scripts\\python.exe scripts\\train_answer_evaluator.py [--dataset ml_data/mohler_asag_raw_open_ended.jsonl] [--output-dir ml_artifacts/answer_evaluator]

Runs real scikit-learn preprocessing, TF-IDF vectorization, cross-validation,
hyperparameter tuning, model comparison, and saves the selected best pipeline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ml.config import DEFAULT_DATASET_PATH  # noqa: E402
from app.ml.evaluate import format_comparison_table  # noqa: E402
from app.ml.train import train_and_compare  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Phase 4 ML answer evaluator models.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Path to genuine labelled dataset (.jsonl/.json/.csv)")
    parser.add_argument("--output-dir", default=str(ROOT / "ml_artifacts" / "answer_evaluator"), help="Directory for model artifacts")
    parser.add_argument("--cv-splits", type=int, default=5)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = ROOT / dataset_path
    if not dataset_path.exists():
        print(f"BLOCKED: Dataset not found: {dataset_path}")
        print("Provide a genuine labelled dataset (see ml_data/README.md and docs/PHASE4_ML_EVALUATION.md).")
        return 2

    print(f"Training on dataset: {dataset_path}")
    report = train_and_compare(dataset_path, output_dir=args.output_dir, cv_splits=args.cv_splits)
    print("\nModel comparison (held-out test metrics):")
    print(format_comparison_table(report["comparison"]))
    best = report["best_model"]
    print(f"\nSelected best model (by CV {report['primary_metric']}): {best.get('model_name')}")
    print(f"Artifacts: {report['artifacts']['model_path']}")
    print(f"Metadata:  {report['artifacts']['metadata_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
