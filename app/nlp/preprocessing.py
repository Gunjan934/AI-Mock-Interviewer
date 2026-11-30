"""Reusable, deterministic text preprocessing helpers.

These functions are deliberately simple: they use only the Python standard
library, preserve technical vocabulary (C++, #, numbers, dotted names) and do
not add stopword removal, stemming or embeddings.

Two cleaners exist because they serve different purposes:

* :func:`normalize_text` flattens text to one line for ML/TF-IDF features.
* :func:`clean_text` keeps newlines so RAG chunking can use paragraph breaks.
"""
from __future__ import annotations

import html
import re
import unicodedata
from typing import Any, Mapping

# Patterns used by normalize_text (single-line, TF-IDF friendly).
_ML_WHITESPACE_RE = re.compile(r"\s+")
_TAG_RE = re.compile(r"<[^>]+>")

# Patterns used by clean_text (keeps line structure for chunking).
_HORIZONTAL_WS_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: Any) -> str:
    """Clean and normalize text without destroying technical vocabulary.

    Kept exactly as it was in ``app.ml.preprocessing``: HTML entities and tags
    are removed, unicode is normalized, whitespace is collapsed to one line,
    and punctuation such as ``C++``, ``#`` and ``.NET`` is preserved.
    """
    if text is None:
        return ""
    s = str(text)
    s = html.unescape(s)
    s = _TAG_RE.sub(" ", s)
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _ML_WHITESPACE_RE.sub(" ", s).strip()
    s = re.sub(r"\s+([,.;:!?%)\]\}])", r"\1", s)
    s = re.sub(r"([\(\[\{])\s+", r"\1", s)
    return s


def clean_text(text: str | None, *, preserve_code_blocks: bool = True) -> str:
    """Clean extracted document text while preserving paragraph boundaries.

    Newlines are kept because RAG chunking relies on them. The
    ``preserve_code_blocks`` keyword is retained for backward compatibility
    with existing imports, even though the cleaner does not alter code blocks.
    """
    if not text:
        return ""
    s = str(text)
    s = html.unescape(s)
    s = _TAG_RE.sub(" ", s)
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in s.split("\n"):
        line = _HORIZONTAL_WS_RE.sub(" ", line).strip()
        lines.append(line)
    s = "\n".join(lines)
    s = _MULTI_NEWLINE_RE.sub("\n\n", s).strip()
    return s


def tokenize(text: str) -> list:
    """Split lowercased text into words, keeping '+' '#' and '.' in tokens.

    This is the tokenizer previously named ``_tokens`` in
    ``app.services.evaluation_service``. Behaviour is unchanged.
    """
    return re.findall(r"[a-z0-9+#.]+", text.lower())


def dedupe_key(text: str) -> str:
    """Build a comparison key for duplicate detection.

    Punctuation is removed here on purpose: this key is only used to detect
    repeated questions, never to build model features or scores. Previously
    named ``normalize_text`` in ``app.ai.services.question_gen``.
    """
    text = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", text).strip()


def is_empty_answer(text: Any) -> bool:
    """True when the answer has no meaningful content after cleaning."""
    return normalize_text(text) == ""


def build_model_text(question: Any = "", student_answer: Any = "", **_: Any) -> str:
    """Create the consistent question-aware representation for ML features.

    Format is fixed for both training and inference:
        "Question: <question>\\nAnswer: <answer>"

    Instructor/reference answers are intentionally excluded because runtime
    evaluation only has the question and the candidate's submitted answer.
    """
    q = normalize_text(question)
    a = normalize_text(student_answer)
    return f"Question: {q}\nAnswer: {a}".strip()


def prepare_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize dataset/runtime fields into a canonical record shape."""
    question = normalize_text(record.get("question", ""))
    answer_raw = record.get("student_answer")
    if answer_raw is None:
        answer_raw = record.get("answer_text")
    if answer_raw is None:
        answer_raw = record.get("answer")
    answer = normalize_text(answer_raw)
    return {
        "id": record.get("id"),
        "question": question,
        "student_answer": answer,
        "instructor_answer": normalize_text(record.get("instructor_answer", "")),
        "score_avg": record.get("score_avg"),
        "text": build_model_text(question=question, student_answer=answer),
    }
