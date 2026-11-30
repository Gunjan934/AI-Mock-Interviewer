"""Backward-compatible import path for ML text preprocessing.

The implementations now live in :mod:`app.nlp.preprocessing`. This module
only re-exports them so existing callers and tests keep working unchanged.
"""
from app.nlp.preprocessing import (
    build_model_text,
    is_empty_answer,
    normalize_text,
    prepare_record,
)

__all__ = ["build_model_text", "is_empty_answer", "normalize_text", "prepare_record"]
