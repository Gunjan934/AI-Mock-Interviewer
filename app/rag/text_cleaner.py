"""Backward-compatible import path for RAG text cleaning.

The implementation now lives in :mod:`app.nlp.preprocessing`. The signature,
including ``preserve_code_blocks``, is unchanged.
"""
from app.nlp.preprocessing import clean_text

__all__ = ["clean_text"]
