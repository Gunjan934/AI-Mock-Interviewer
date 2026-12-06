"""Configuration and constants for Phase 4 ML answer evaluation."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

# Runtime config defaults (overridden by Flask app config / env)
DEFAULT_ML_ENABLED = False
DEFAULT_MODEL_PATH = BASE_DIR / "ml_artifacts" / "answer_evaluator" / "best_model.joblib"
DEFAULT_METADATA_PATH = BASE_DIR / "ml_artifacts" / "answer_evaluator" / "model_metadata.json"
DEFAULT_DATASET_PATH = BASE_DIR / "ml_data" / "mohler_asag_raw_open_ended.jsonl"

# Target schema for Mohler ASAG score_avg (0-5). Original numeric score is preserved.
# Boundaries are explicit and deterministic.
QUALITY_LABELS = ["Poor", "Below Average", "Average", "Good", "Excellent"]
LABEL_ORDER = {name: i for i, name in enumerate(QUALITY_LABELS)}


def score_to_label(score: float) -> str:
    """Map a 0-5 numeric answer score to an ordinal quality label.

    Mapping (inclusive lower bound except 0, inclusive upper bound at 5):
      [0.0, 1.0)  -> Poor
      [1.0, 2.0)  -> Below Average
      [2.0, 3.0)  -> Average
      [3.0, 4.0)  -> Good
      [4.0, 5.0]  -> Excellent
    """
    try:
        s = float(score)
    except Exception:
        raise ValueError(f"Invalid numeric score: {score!r}")
    if s != s:  # NaN
        raise ValueError(f"Invalid numeric score: {score!r}")
    if s < 0.0 or s > 5.0:
        raise ValueError(f"Score out of supported range [0,5]: {s}")
    if s < 1.0:
        return "Poor"
    if s < 2.0:
        return "Below Average"
    if s < 3.0:
        return "Average"
    if s < 4.0:
        return "Good"
    return "Excellent"


def resolve_path(value, base_dir: Path | None = None) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return (base_dir or BASE_DIR) / p


def env_flag(name: str, default: bool = False) -> bool:
    raw = str(os.environ.get(name, "") or "").strip().lower()
    if not raw:
        return bool(default)
    return raw in {"1", "true", "yes", "on"}
