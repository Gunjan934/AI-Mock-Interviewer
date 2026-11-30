"""Consolidated NLP helpers for the application.

Import the canonical functions from here:

    from app.nlp import clean_text, normalize_text, tokenize, dedupe_key
    from app.nlp.similarity import distance_to_similarity

Old import paths (``app.ml.preprocessing``, ``app.rag.text_cleaner``,
``app.services.evaluation_service._tokens``) remain as thin compatibility
shims so existing callers and tests keep working.
"""
from app.nlp.preprocessing import (
    build_model_text,
    clean_text,
    dedupe_key,
    is_empty_answer,
    normalize_text,
    prepare_record,
    tokenize,
)

__all__ = [
    "build_model_text",
    "clean_text",
    "dedupe_key",
    "is_empty_answer",
    "normalize_text",
    "prepare_record",
    "tokenize",
]
