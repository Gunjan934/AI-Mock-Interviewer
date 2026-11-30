"""Configuration and constants for the fresh ML answer evaluator.

Only one model family is used: TF-IDF + LinearSVC. The configuration below is
shared by offline training (``scripts/train_ml_evaluator.py``) and runtime
inference (``app.ml.predictor``) so that both use the exact same label space and
text representation.
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

# Dedicated artifact directory for the fresh evaluator. Archived artifacts live
# in archive/previous_evaluators/ and are never read by this module.
ARTIFACT_DIR = BASE_DIR / "ml_artifacts" / "ml_evaluator"
MODEL_FILENAME = "linear_svc_model.joblib"
METADATA_FILENAME = "model_metadata.json"

# Runtime config defaults (overridden by Flask app config / environment).
DEFAULT_ML_ENABLED = False
DEFAULT_MODEL_PATH = ARTIFACT_DIR / MODEL_FILENAME
DEFAULT_METADATA_PATH = ARTIFACT_DIR / METADATA_FILENAME
DEFAULT_DATASET_PATH = BASE_DIR / "ml_data" / "mohler_asag_raw_open_ended.jsonl"

# Target schema for Mohler ASAG ``score_avg`` (0-5). The numeric score is kept
# in the dataset; the ordinal label is derived deterministically below.
QUALITY_LABELS = ["Poor", "Below Average", "Average", "Good", "Excellent"]
LABEL_ORDER = {name: i for i, name in enumerate(QUALITY_LABELS)}

SCORE_TO_LABEL_RANGES = {
    "Poor": "[0.0, 1.0)",
    "Below Average": "[1.0, 2.0)",
    "Average": "[2.0, 3.0)",
    "Good": "[3.0, 4.0)",
    "Excellent": "[4.0, 5.0]",
}

TEXT_REPRESENTATION = "Question: <question>\\nAnswer: <student_answer>"


def score_to_label(score: float) -> str:
    """Map a 0-5 numeric answer score to an ordinal quality label.

    Boundaries are inclusive at the lower end and exclusive at the upper end,
    except for the final bucket which includes 5.0::

        [0.0, 1.0)  -> Poor
        [1.0, 2.0)  -> Below Average
        [2.0, 3.0)  -> Average
        [3.0, 4.0)  -> Good
        [4.0, 5.0]  -> Excellent
    """
    try:
        s = float(score)
    except (TypeError, ValueError):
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
    """Resolve a path relative to the project root unless already absolute."""
    p = Path(value)
    if p.is_absolute():
        return p
    return (base_dir or BASE_DIR) / p


def env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean flag from the environment."""
    raw = str(os.environ.get(name, "") or "").strip().lower()
    if not raw:
        return bool(default)
    return raw in {"1", "true", "yes", "on"}
