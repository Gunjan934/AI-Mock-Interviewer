"""Evaluate a saved Phase 4 ML answer-evaluation artifact on the held-out test split.

Usage:
  .venv\\Scripts\\python.exe scripts\\evaluate_answer_evaluator.py [--dataset ...] [--model ...] [--metadata ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ml.config import DEFAULT_DATASET_PATH, DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH  # noqa: E402
from app.ml.evaluate import evaluate_saved_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved Phase 4 ML answer evaluator.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA_PATH))
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = ROOT / dataset_path
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    metadata_path = Path(args.metadata)
    if not metadata_path.is_absolute():
        metadata_path = ROOT / metadata_path

    if not dataset_path.exists():
        print(f"BLOCKED: Dataset not found: {dataset_path}")
        return 2
    if not model_path.exists():
        print(f"BLOCKED: Model artifact not found: {model_path}")
        print("Train first: python scripts/train_answer_evaluator.py")
        return 2

    report = evaluate_saved_model(model_path, dataset_path, metadata_path=metadata_path if metadata_path.exists() else None)
    metrics = report["test_metrics"]
    print("Held-out test metrics:")
    for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"):
        print(f"  {k}: {metrics[k]:.4f}")
    print("\nConfusion matrix (rows=true, cols=pred, labels order as target_labels):")
    print(json.dumps(metrics["confusion_matrix"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
