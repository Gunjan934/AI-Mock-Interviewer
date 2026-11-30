"""Runtime prediction service for the TF-IDF + LinearSVC evaluator.

The predictor loads the saved pipeline once, builds exactly the same
question-aware text representation used during training, and never invents a
score. LinearSVC has no calibrated probabilities, so ``confidence`` stays
``None`` with an explicit explanation instead of a fabricated number.
"""
from __future__ import annotations

import logging
from typing import Any

from app.ml.config import QUALITY_LABELS, resolve_path
from app.ml.model_registry import ModelArtifactError, load_model_artifact
from app.nlp.preprocessing import build_model_text, normalize_text

logger = logging.getLogger(__name__)


class MLPredictor:
    """Load a trained pipeline once and serve single-answer predictions."""

    def __init__(self, model_path, metadata_path):
        self.model_path = resolve_path(model_path)
        self.metadata_path = resolve_path(metadata_path)
        self._loaded = None
        self._load_error = None

    def _ensure_loaded(self):
        if self._loaded is not None:
            return self._loaded
        try:
            self._loaded = load_model_artifact(self.model_path, self.metadata_path)
            self._load_error = None
            return self._loaded
        except Exception as exc:
            self._load_error = str(exc)
            raise ModelArtifactError(self._load_error) from exc

    @property
    def available(self) -> bool:
        try:
            self._ensure_loaded()
            return True
        except Exception:
            return False

    def predict(self, *, question: str = "", answer_text: str = "", **_: Any) -> dict[str, Any]:
        answer = normalize_text(answer_text)
        if not answer:
            raise ValueError("Cannot generate an ML prediction for an empty answer.")
        loaded = self._ensure_loaded()
        text = build_model_text(question=question, student_answer=answer)
        pipeline = loaded.pipeline
        pred = pipeline.predict([text])[0]
        label = str(pred)
        if label not in QUALITY_LABELS:
            raise ModelArtifactError(f"Model produced unsupported label: {label!r}")

        result: dict[str, Any] = {
            "available": True,
            "predicted_label": label,
            "model_name": loaded.metadata.get("model_name"),
            "model_version": loaded.metadata.get("model_version"),
            "dataset": loaded.metadata.get("dataset", {}),
            "trained_at": loaded.metadata.get("trained_at"),
            "selection_metric": loaded.metadata.get("selection_metric"),
            "text_representation": loaded.metadata.get("text_representation"),
            "target_labels": loaded.metadata.get("target_labels", QUALITY_LABELS),
            "confidence": None,
            "probabilities": None,
            "evaluator_kind": "ml_v1",
            "confidence_note": loaded.metadata.get(
                "confidence_note",
                "LinearSVC does not output calibrated probabilities; confidence is not reported.",
            ),
        }

        # Only report probabilities if the artifact genuinely supports them.
        if hasattr(pipeline, "predict_proba"):
            try:
                proba = pipeline.predict_proba([text])[0]
                classes = [str(c) for c in getattr(pipeline, "classes_", QUALITY_LABELS)]
                probs = {cls: float(p) for cls, p in zip(classes, proba)}
                ordered = {lab: float(probs.get(lab, 0.0)) for lab in QUALITY_LABELS}
                result["probabilities"] = ordered
                result["confidence"] = float(ordered.get(label, 0.0))
                result["confidence_type"] = "predicted_probability"
                result["confidence_note"] = "Probability from estimator predict_proba (not separately calibrated)."
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("ML probability output unavailable: %s", exc)
        return result


_predictor_cache: dict[tuple[str, str], MLPredictor] = {}


def get_ml_predictor(model_path, metadata_path) -> MLPredictor:
    key = (str(resolve_path(model_path)), str(resolve_path(metadata_path)))
    pred = _predictor_cache.get(key)
    if pred is None:
        pred = MLPredictor(model_path, metadata_path)
        _predictor_cache[key] = pred
    return pred


def clear_predictor_cache() -> None:
    _predictor_cache.clear()


def predict_answer_quality(
    *, question: str = "", answer_text: str = "", model_path=None, metadata_path=None
) -> dict[str, Any]:
    if model_path is None or metadata_path is None:
        raise ModelArtifactError("ML model path/metadata path not configured.")
    predictor = get_ml_predictor(model_path, metadata_path)
    return predictor.predict(question=question, answer_text=answer_text)
