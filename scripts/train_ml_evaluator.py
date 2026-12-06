"""Train the fresh TF-IDF + LinearSVC answer evaluator.

Usage::

    .venv\\Scripts\\python.exe scripts\\train_ml_evaluator.py
    .venv\\Scripts\\python.exe scripts\\train_ml_evaluator.py --dataset ml_data/mohler_asag_raw_open_ended.jsonl

Tuning uses the training/validation splits only. The held-out,
question-group-disjoint test split is evaluated once at the end.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ml.config import ARTIFACT_DIR, DEFAULT_DATASET_PATH  # noqa: E402
from app.ml.evaluate import format_metrics_table  # noqa: E402
from app.ml.train import train_ml_evaluator  # noqa: E402


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the TF-IDF + LinearSVC answer evaluator.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Genuine labelled dataset (.jsonl/.json/.csv)")
    parser.add_argument("--output-dir", default=str(ARTIFACT_DIR), help="Directory for new model artifacts")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    args = parser.parse_args()

    dataset_path = _resolve(args.dataset)
    if not dataset_path.exists():
        print(f"BLOCKED: Dataset not found: {dataset_path}")
        print("Provide a genuine labelled dataset (see ml_data/README.md).")
        return 2

    print(f"Dataset: {dataset_path}")
    report = train_ml_evaluator(
        dataset_path,
        output_dir=_resolve(args.output_dir),
        random_state=args.random_state,
        test_size=args.test_size,
        val_size=args.val_size,
    )

    split = report["split"]
    print("\nDataset / split")
    print(f"  records after validation: {report['dataset']['records_after_validation']}")
    for name in ("train", "val", "test"):
        print(
            f"  {name:<5}: {split['sizes'][name]:>5} records, "
            f"{split['question_groups'][name]:>3} question groups"
        )
    print(f"  question-group overlap: {split['question_group_overlap']}")

    print("\nValidation tuning (training-FIT TF-IDF, validation scoring):")
    for r in report["validation_results"]:
        print(f"  C={r['params'].get('clf__C')} ngram={r['params'].get('tfidf__ngram_range')} "
              f"-> macro-F1={r['validation_f1_macro']:.4f}")
    print(f"Selected params: {json.dumps(report['best']['params'], sort_keys=True)}")

    print("\nHeld-out test metrics (unseen question groups):")
    print(format_metrics_table(report["test_metrics"]))
    print("\nExcellent-bias check:")
    print(json.dumps(report["bias_check"], indent=2))
    print("\nMajority-class baseline comparison:")
    print(json.dumps(report["baseline_comparison"], indent=2))

    print("\nSaved artifacts:")
    for key, value in report["artifacts"].items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
