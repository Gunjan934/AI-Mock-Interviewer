"""Dataset loading, validation and question-group-disjoint splitting.

The important change from the archived implementation is :func:`split_dataset`:
it **always** splits by question group. The old heuristic could fall back to a
row-level split, which leaked questions between train/validation/test.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from app.ml.config import QUALITY_LABELS, score_to_label
from app.nlp.preprocessing import build_model_text, normalize_text

REQUIRED_COLUMNS = {"question", "student_answer", "score_avg"}
OPTIONAL_COLUMNS = {"id", "instructor_answer", "score_grader_1", "score_grader_2"}


class DatasetValidationError(ValueError):
    """Raised when a dataset is missing, malformed, or unsuitable for training."""


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Load a labelled dataset from JSONL, JSON or CSV into raw records."""
    p = Path(path)
    if not p.exists():
        raise DatasetValidationError(f"Dataset file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise DatasetValidationError(f"Invalid JSON on line {line_no}: {exc}") from exc
        return rows
    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "rows" in data:
            data = data["rows"]
        if not isinstance(data, list):
            raise DatasetValidationError("JSON dataset must be a list of records or contain a 'rows' list.")
        return data
    if suffix == ".csv":
        return pd.read_csv(p, dtype=str, keep_default_na=True).to_dict(orient="records")
    raise DatasetValidationError(f"Unsupported dataset format: {suffix} (expected .jsonl, .json, or .csv)")


def dataset_fingerprint(path: str | Path) -> str:
    """SHA-256 of the dataset file, recorded in metadata for reproducibility."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _clean_text_field(value: Any) -> str:
    return "" if _is_missing(value) else normalize_text(value)


def _coerce_score(value: Any) -> float:
    if _is_missing(value):
        raise DatasetValidationError("Missing score_avg value")
    if isinstance(value, str) and not value.strip():
        raise DatasetValidationError("Missing score_avg value")
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError(f"Invalid score_avg value: {value!r}") from exc
    if score != score:
        raise DatasetValidationError("Missing score_avg value")
    return score


def _question_group(record_id: Any, question: str) -> str:
    """Group answers to the same question together.

    Mohler IDs look like ``E01.Q01.A00``; ``E01.Q01`` identifies the question.
    Without an ID, a stable hash of the normalized question text is used.
    """
    if not _is_missing(record_id):
        parts = str(record_id).split(".")
        if len(parts) >= 2:
            return ".".join(parts[:2])
    return hashlib.sha1(question.encode("utf-8")).hexdigest()[:16]


def validate_and_prepare(records: Iterable[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean the dataset, derive ordinal labels, and report preparation stats."""
    rows = list(records)
    if not rows:
        raise DatasetValidationError("Dataset is empty.")

    df = pd.DataFrame(rows)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DatasetValidationError(f"Dataset missing required columns: {missing_cols}")

    stats: dict[str, Any] = {
        "records_loaded": len(df),
        "available_columns": list(df.columns),
    }

    df["question"] = df["question"].map(_clean_text_field)
    df["student_answer"] = df["student_answer"].map(_clean_text_field)
    if "instructor_answer" in df.columns:
        df["instructor_answer"] = df["instructor_answer"].map(_clean_text_field)
    else:
        df["instructor_answer"] = ""

    before = len(df)
    df = df[df["question"] != ""].copy()
    stats["dropped_missing_question"] = before - len(df)

    before = len(df)
    df = df[df["student_answer"] != ""].copy()
    stats["dropped_missing_or_empty_answer"] = before - len(df)

    valid_rows: list[tuple[Any, float]] = []
    invalid_targets = 0
    for idx, row in df.iterrows():
        try:
            score = _coerce_score(row["score_avg"])
            score_to_label(score)  # validates range as a side effect
            valid_rows.append((idx, score))
        except (DatasetValidationError, ValueError):
            invalid_targets += 1
    stats["dropped_invalid_target"] = invalid_targets
    df = df.loc[[i for i, _ in valid_rows]].copy()
    df["score_avg"] = [s for _, s in valid_rows]
    df["label"] = df["score_avg"].map(score_to_label)

    dup_key = (
        df["question"].str.lower() + "\n"
        + df["student_answer"].str.lower() + "\n"
        + df["score_avg"].astype(str)
    )
    stats["duplicate_records"] = int(dup_key.duplicated().sum())
    before = len(df)
    df = df.loc[~dup_key.duplicated()].copy()
    stats["dropped_duplicates"] = before - len(df)

    if df.empty:
        raise DatasetValidationError("No valid labelled records remain after validation/preprocessing.")

    # One consistent text representation for training AND inference.
    df["text"] = [
        build_model_text(question=q, student_answer=a)
        for q, a in zip(df["question"], df["student_answer"])
    ]

    id_values = df["id"] if "id" in df.columns else pd.Series([None] * len(df), index=df.index)
    df["question_group"] = [
        _question_group(rid, q) for rid, q in zip(id_values, df["question"])
    ]

    stats["records_after_validation"] = len(df)
    stats["label_distribution"] = {k: int(v) for k, v in Counter(df["label"]).items()}
    stats["label_distribution_ordered"] = {
        lab: int((df["label"] == lab).sum()) for lab in QUALITY_LABELS
    }
    stats["num_questions"] = int(df["question"].nunique())
    stats["num_question_groups"] = int(df["question_group"].nunique())
    stats["shape"] = [int(df.shape[0]), int(df.shape[1])]
    return df.reset_index(drop=True), stats


def _can_stratify_by_group(y: np.ndarray, groups: np.ndarray, n_splits: int) -> bool:
    """StratifiedGroupKFold needs >= n_splits examples per class and group."""
    if len(set(groups.tolist())) < n_splits:
        return False
    counts = Counter(y.tolist())
    return bool(counts) and min(counts.values()) >= n_splits


def _stratified_group_holdout(
    y: np.ndarray, groups: np.ndarray, n_splits: int, random_state: int
) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fit_idx, holdout_idx = next(splitter.split(np.zeros(len(y)), y, groups))
    return np.asarray(fit_idx), np.asarray(holdout_idx)


def _deterministic_group_holdout(
    indices: np.ndarray, groups: np.ndarray, fraction: float, random_state: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fallback that is group-disjoint even for tiny/very unbalanced fixtures."""
    unique_groups = list(dict.fromkeys(groups[indices].tolist()))
    rng = np.random.default_rng(random_state)
    rng.shuffle(unique_groups)
    if len(unique_groups) < 2:
        return indices, indices[:0]
    n_hold = max(1, int(round(len(unique_groups) * float(fraction))))
    n_hold = min(n_hold, len(unique_groups) - 1)  # always leave groups behind
    hold_groups = set(unique_groups[:n_hold])
    hold_mask = np.array([g in hold_groups for g in groups[indices]], dtype=bool)
    return indices[~hold_mask], indices[hold_mask]


def _counts(labels: np.ndarray) -> dict[str, int]:
    c = Counter(labels.tolist())
    return {lab: int(c.get(lab, 0)) for lab in QUALITY_LABELS}


def split_dataset(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return group-disjoint train/validation/test frames plus split details.

    ``test_size`` and ``val_size`` are fractions of the full dataset. Splitting
    is done on ``question_group`` (answers to the same question never cross
    splits). A stratified group split is used when every class has enough
    examples; a small deterministic group-level fallback covers toy fixtures.
    Never falls back to a row-level split.
    """
    if df.empty:
        raise DatasetValidationError("Cannot split an empty dataset.")
    if "question_group" not in df.columns:
        raise DatasetValidationError("Dataset must have a 'question_group' column; call validate_and_prepare first.")

    groups = df["question_group"].to_numpy()
    y = df["label"].to_numpy()
    indices = np.arange(len(df))

    n_test_splits = max(2, min(10, int(round(1.0 / float(test_size)))))
    if _can_stratify_by_group(y, groups, n_test_splits):
        fit_idx, test_idx = _stratified_group_holdout(y, groups, n_test_splits, random_state)
        test_strategy = "stratified_group_kfold"
    else:
        fit_idx, test_idx = _deterministic_group_holdout(indices, groups, test_size, random_state)
        test_strategy = "group_disjoint_deterministic"

    # val_size is a fraction of the whole dataset, so express it relative to
    # the data left after the test holdout has been removed.
    relative_val = float(val_size) / max(1.0 - float(test_size), 1e-9)
    n_val_splits = max(2, min(10, int(round(1.0 / relative_val)))) if len(fit_idx) else 2
    if len(fit_idx) and _can_stratify_by_group(y[fit_idx], groups[fit_idx], n_val_splits):
        fit_local, val_local = _stratified_group_holdout(
            y[fit_idx], groups[fit_idx], n_val_splits, random_state + 1
        )
        val_strategy = "stratified_group_kfold"
    else:
        fit_local, val_local = _deterministic_group_holdout(
            np.arange(len(fit_idx)), groups[fit_idx], relative_val, random_state + 1
        )
        val_strategy = "group_disjoint_deterministic"

    train_idx = fit_idx[fit_local]
    val_idx = fit_idx[val_local]

    # Hard guarantees: partition of rows and zero question-group overlap.
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(df)
    train_groups, val_groups, test_groups = (
        set(groups[train_idx].tolist()),
        set(groups[val_idx].tolist()),
        set(groups[test_idx].tolist()),
    )
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    info: dict[str, Any] = {
        "random_state": random_state,
        "test_size": test_size,
        "val_size": val_size,
        "split_strategy": {
            "train_test": test_strategy,
            "train_val": val_strategy,
            "guarantee": "question_group_disjoint",
        },
        "n_splits": {"test": n_test_splits, "val": n_val_splits},
        "sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "question_groups": {
            "train": len(train_groups),
            "val": len(val_groups),
            "test": len(test_groups),
            "total": len(set(groups.tolist())),
        },
        "question_group_overlap": {"train_test": 0, "train_val": 0, "val_test": 0},
        "label_distribution": {
            "train": _counts(y[train_idx]),
            "val": _counts(y[val_idx]),
            "test": _counts(y[test_idx]),
        },
    }
    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
        info,
    )


def load_and_prepare_dataset(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convenience wrapper: load records, validate them and report provenance."""
    records = load_records(path)
    df, stats = validate_and_prepare(records)
    stats["dataset_path"] = str(path)
    try:
        stats["dataset_fingerprint_sha256"] = dataset_fingerprint(path)
    except OSError:
        stats["dataset_fingerprint_sha256"] = None
    return df, stats
