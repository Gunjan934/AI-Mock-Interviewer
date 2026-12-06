"""Predict answer quality with the trained ANN (standalone, no Flask).

Run:
    python scripts/predict_ann_answer.py "Lists are mutable, tuples are immutable"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.nlp import build_model_text  # noqa: E402

ARTIFACT_DIR = PROJECT_ROOT / "ml_artifacts" / "ann_evaluator"


def load_ann():
    """Load the saved model, TF-IDF vectorizer and label encoder once."""
    model = keras.models.load_model(ARTIFACT_DIR / "answer_ann.keras")
    tfidf = joblib.load(ARTIFACT_DIR / "tfidf_vectorizer.joblib")
    encoder = joblib.load(ARTIFACT_DIR / "label_encoder.joblib")
    metadata = json.loads((ARTIFACT_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    return model, tfidf, encoder, metadata


def predict_answer(answer_text: str, question: str = "") -> dict:
    """Return predicted label, confidence and all class probabilities."""
    if not (answer_text or "").strip():
        raise ValueError("Cannot predict quality for an empty answer.")

    model, tfidf, encoder, metadata = load_ann()
    text = build_model_text(question=question, student_answer=answer_text)
    vector = tfidf.transform([text]).toarray()
    probabilities = model.predict(vector, verbose=0)[0]
    index = int(probabilities.argmax())

    return {
        "predicted_label": str(encoder.inverse_transform([index])[0]),
        "confidence": float(probabilities[index]),
        "probabilities": {
            str(label): float(prob)
            for label, prob in zip(encoder.classes_, probabilities)
        },
        "model_version": metadata.get("model_version"),
    }


if __name__ == "__main__":
    answer = " ".join(sys.argv[1:]) or "Python lists are mutable while tuples are immutable."
    result = predict_answer(answer, question="What is the difference between a list and a tuple?")
    print("answer:", answer[:100])
    print("predicted label:", result["predicted_label"])
    print("confidence:", round(result["confidence"], 4))
    print("probabilities:", {k: round(v, 4) for k, v in result["probabilities"].items()})
    print("model:", result["model_version"])
