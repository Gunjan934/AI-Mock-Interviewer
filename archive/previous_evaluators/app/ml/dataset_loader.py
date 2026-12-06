"""Dataset loading, validation, and splitting for Phase 4 ML evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from app.ml.config import QUALITY_LABELS, score_to_label
from app.ml.preprocessing import build_model_text, normalize_text

REQUIRED_COLUMNS = {"question", "student_answer", "score_avg"}
OPTIONAL_COLUMNS = {"id", "instructor_answer", "score_grader_1", "score_grader_2"}


class DatasetValidationError(ValueError):
    """Raised when a dataset is missing, malformed, or unsuitable for training."""


def load_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise DatasetValidationError(f"Dataset file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise DatasetValidationError(f"Invalid JSON on line {i}: {e}") from e
        return rows
    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "rows" in data:
            data = data["rows"]
        if not isinstance(data, list):
            raise DatasetValidationError("JSON dataset must be a list of records or contain a 'rows' list.")
        return data
    if suffix == ".csv":
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    raise DatasetValidationError(f"Unsupported dataset format: {suffix} (expected .jsonl, .json, or .csv)")


def dataset_fingerprint(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _coerce_score(value: Any) -> float:
    if value is None:
        raise DatasetValidationError("Missing score_avg value")
    # pandas may represent missing as NaN
    try:
        if value != value:  # NaN
            raise DatasetValidationError("Missing score_avg value")
    except Exception:
        pass
    if isinstance(value, str) and not value.strip():
        raise DatasetValidationError("Missing score_avg value")
    try:
        score = float(value)
    except Exception as e:
        raise DatasetValidationError(f"Invalid score_avg value: {value!r}") from e
    if score != score:
        raise DatasetValidationError("Missing score_avg value")
    return score


def validate_and_prepare(records: Iterable[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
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

    # Normalize core text fields
    df["question"] = df["question"].map(normalize_text)
    df["student_answer"] = df["student_answer"].map(normalize_text)
    if "instructor_answer" in df.columns:
        df["instructor_answer"] = df["instructor_answer"].map(normalize_text)
    else:
        df["instructor_answer"] = ""

    # Drop rows with missing question/answer/label after normalization/coercion
    before = len(df)
    df = df[df["question"] != ""].copy()
    stats["dropped_missing_question"] = before - len(df)

    before = len(df)
    df = df[df["student_answer"] != ""].copy()
    stats["dropped_missing_or_empty_answer"] = before - len(df)

    # Validate/coerce scores and derive labels
    valid_idx = []
    invalid_labels = 0
    for idx, row in df.iterrows():
        try:
            score = _coerce_score(row["score_avg"])
            score_to_label(score)
            valid_idx.append((idx, score))
        except Exception:
            invalid_labels += 1
    stats["dropped_invalid_target"] = invalid_labels
    kept_idx = [i for i, _ in valid_idx]
    kept_scores = [s for _, s in valid_idx]
    df = df.loc[kept_idx].copy()
    df["score_avg"] = kept_scores
    df["label"] = df["score_avg"].map(score_to_label)

    # Duplicates: exact duplicate question+answer+score treated as duplicates
    dup_key = df["question"].str.lower() + "\n" + df["student_answer"].str.lower() + "\n" + df["score_avg"].astype(str)
    stats["duplicate_records"] = int(dup_key.duplicated().sum())
    before = len(df)
    df = df.loc[~dup_key.duplicated()].copy()
    stats["dropped_duplicates"] = before - len(df)

    if df.empty:
        raise DatasetValidationError("No valid labeled records remain after validation/preprocessing.")

    # Consistent question-aware text representation
    df["text"] = [build_model_text(q, a) for q, a in zip(df["question"], df["student_answer"])]

    # Question grouping to reduce leakage across train/val/test for same question
    if "id" in df.columns:
        # Mohler IDs like E01.Q01.A00 -> group by exercise+question (E01.Q01)
        def qgroup(x):
            s = str(x)
            parts = s.split(".")
            return ".".join(parts[:2]) if len(parts) >= 2 else s
        df["question_group"] = df["id"].map(qgroup)
    else:
        df["question_group"] = df["question"].map(lambda q: hashlib.sha1(q.encode("utf-8")).hexdigest()[:16])

    stats["records_after_validation"] = len(df)
    stats["label_distribution"] = {k: int(v) for k, v in Counter(df["label"]).items()}
    stats["label_distribution_ordered"] = {lab: int((df["label"] == lab).sum()) for lab in QUALITY_LABELS}
    stats["num_questions"] = int(df["question"].nunique())
    stats["num_question_groups"] = int(df["question_group"].nunique())
    return df, stats


def split_dataset(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split into train/val/test with leakage-aware grouping.

    - Groups by question_group so answers to the same question do not leak across splits.
    - Uses grouped splitting when feasible; falls back to stratified row split only if
      grouping is not possible.
    - Val size is expressed as a fraction of the original dataset; converted relative
      to the train remainder.
    """
    info: dict[str, Any] = {"random_state": random_state, "test_size": test_size, "val_size": val_size}
    if df.empty:
        raise DatasetValidationError("Cannot split an empty dataset.")

    groups = df["question_group"]
    n_groups = groups.nunique()
    can_group = n_groups >= 3 and n_groups >= len(df) * 0.05  # heuristic

    if can_group:
        info["split_strategy"] = "grouped_by_question_group"
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(df, groups=groups))
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()
        rel_val = val_size / max(1e-9, (1.0 - test_size))
        # ensure val split possible
        if train_df["question_group"].nunique() >= 2 and rel_val > 0:
            gss_val = GroupShuffleSplit(n_splits=1, test_size=min(0.5, max(0.1, rel_val)), random_state=random_state)
            tr_idx, val_idx = next(gss_val.split(train_df, groups=train_df["question_group"]))
            val_df = train_df.iloc[val_idx].copy()
            train_df = train_df.iloc[tr_idx].copy()
        else:
            val_df = train_df.iloc[0:0].copy()
    else:
        info["split_strategy"] = "stratified_rows_fallback"
        strat = df["label"] if df["label"].nunique() > 1 else None
        try:
            train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=strat)
        except ValueError:
            train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=None)
        rel_val = val_size / max(1e-9, (1.0 - test_size))
        strat_tr = train_df["label"] if train_df["label"].nunique() > 1 else None
        try:
            train_df, val_df = train_test_split(train_df, test_size=min(0.5, max(0.05, rel_val)), random_state=random_state, stratify=strat_tr)
        except ValueError:
            train_df, val_df = train_test_split(train_df, test_size=min(0.5, max(0.05, rel_val)), random_state=random_state, stratify=None)

    # leakage checks
    leak_train_test = set(train_df["question_group"]) & set(test_df["question_group"])
    leak_train_val = set(train_df["question_group"]) & set(val_df["question_group"])
    leak_val_test = set(val_df["question_group"]) & set(test_df["question_group"])
    info["sizes"] = {"train": len(train_df), "val": len(val_df), "test": len(test_df)}
    info["question_group_overlap"] = {
        "train_test": len(leak_train_test),
        "train_val": len(leak_train_val),
        "val_test": len(leak_val_test),
    }
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True), info


def load_and_prepare_dataset(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    records = load_records(path)
    df, stats = validate_and_prepare(records)
    stats["dataset_path"] = str(path)
    try:
        stats["dataset_fingerprint_sha256"] = dataset_fingerprint(path)
    except Exception:
        stats["dataset_fingerprint_sha256"] = None
    return df, stats
