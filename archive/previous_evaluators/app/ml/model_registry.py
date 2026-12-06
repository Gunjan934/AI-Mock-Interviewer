"""Model artifact discovery, loading, and validation for Phase 4."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from app.ml.config import QUALITY_LABELS, resolve_path


class ModelArtifactError(RuntimeError):
    pass


@dataclass
class LoadedModel:
    pipeline: Any
    metadata: dict[str, Any]
    model_path: Path
    metadata_path: Path


REQUIRED_METADATA_KEYS = {
    "model_name",
    "model_version",
    "target_labels",
    "text_representation",
    "dataset",
    "trained_at",
}


def load_metadata(metadata_path: str | Path) -> dict[str, Any]:
    p = Path(metadata_path)
    if not p.exists():
        raise ModelArtifactError(f"Metadata file not found: {p}")
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise ModelArtifactError(f"Metadata is not valid JSON: {e}") from e
    if not isinstance(meta, dict):
        raise ModelArtifactError("Metadata must be a JSON object.")
    missing = [k for k in REQUIRED_METADATA_KEYS if k not in meta]
    if missing:
        raise ModelArtifactError(f"Metadata missing required keys: {missing}")
    labels = meta.get("target_labels")
    if list(labels) != list(QUALITY_LABELS):
        raise ModelArtifactError(
            f"Metadata target_labels {labels!r} do not match supported labels {QUALITY_LABELS!r}."
        )
    return meta


def load_model_artifact(model_path: str | Path, metadata_path: str | Path) -> LoadedModel:
    mp = Path(model_path)
    metap = Path(metadata_path)
    if not mp.exists():
        raise ModelArtifactError(f"Model artifact not found: {mp}")
    meta = load_metadata(metap)
    try:
        pipeline = joblib.load(mp)
    except Exception as e:
        raise ModelArtifactError(f"Failed to load model artifact: {e}") from e
    # Basic compatibility checks
    if not hasattr(pipeline, "predict"):
        raise ModelArtifactError("Loaded artifact does not provide a predict() method.")
    classes = getattr(pipeline, "classes_", None)
    if classes is None and hasattr(pipeline, "named_steps"):
        # try final estimator
        steps = list(getattr(pipeline, "named_steps", {}).values())
        if steps:
            classes = getattr(steps[-1], "classes_", None)
    if classes is not None:
        cls = [str(c) for c in list(classes)]
        if set(cls) != set(QUALITY_LABELS):
            raise ModelArtifactError(
                f"Model classes {cls!r} are incompatible with supported labels {QUALITY_LABELS!r}."
            )
    return LoadedModel(pipeline=pipeline, metadata=meta, model_path=mp, metadata_path=metap)


def artifact_status(model_path: str | Path, metadata_path: str | Path) -> dict[str, Any]:
    try:
        loaded = load_model_artifact(model_path, metadata_path)
        return {
            "available": True,
            "model_name": loaded.metadata.get("model_name"),
            "model_version": loaded.metadata.get("model_version"),
            "trained_at": loaded.metadata.get("trained_at"),
            "target_labels": loaded.metadata.get("target_labels"),
            "text_representation": loaded.metadata.get("text_representation"),
        }
    except Exception as e:
        return {"available": False, "reason": str(e)}
