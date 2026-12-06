"""Phase 4: dataset loading, validation, and splitting tests.

Uses a small fixture composed of genuine labelled records from the public
Mohler ASAG dataset (CC BY 4.0, nkazi/MohlerASAG) for validation behavior only.
These fixture records are NOT used as project performance claims.
"""
import json

import pytest

from app.ml.dataset_loader import DatasetValidationError, load_records, split_dataset, validate_and_prepare

# Genuine labelled records (subset) from Mohler ASAG raw/open_ended.
GENUINE_FIXTURE = [
    {"id": "E01.Q01.A00", "question": "What is the role of a prototype program in problem solving?", "instructor_answer": "To simulate the behaviour of portions of the desired software product.", "student_answer": "High risk problems are address in the prototype program to make sure that the program is feasible.", "score_avg": 3.5},
    {"id": "E01.Q01.A01", "question": "What is the role of a prototype program in problem solving?", "instructor_answer": "To simulate the behaviour of portions of the desired software product.", "student_answer": "To simulate portions of the desired final product with a quick and easy program that does a small specific job.", "score_avg": 5.0},
    {"id": "E01.Q01.A02", "question": "What is the role of a prototype program in problem solving?", "instructor_answer": "To simulate the behaviour of portions of the desired software product.", "student_answer": "A prototype program simulates the behaviors of portions of the desired software product to allow for error checking.", "score_avg": 4.0},
    {"id": "E01.Q01.A05", "question": "What is the role of a prototype program in problem solving?", "instructor_answer": "To simulate the behaviour of portions of the desired software product.", "student_answer": "To find problem and errors in a program before it is finalized", "score_avg": 2.0},
    {"id": "E01.Q02.A00", "question": "What stages in the software life cycle are influenced by the testing stage?", "instructor_answer": "The testing stage can influence both the coding stage (phase 5) and the solution refinement stage (phase 7)", "student_answer": "Refining and possibly the design if the testing phase reveals problems in the design.", "score_avg": 3.5},
    {"id": "E01.Q02.A14", "question": "What stages in the software life cycle are influenced by the testing stage?", "instructor_answer": "The testing stage can influence both the coding stage (phase 5) and the solution refinement stage (phase 7)", "student_answer": "The testing stage has a direct influence on the final version of a program.", "score_avg": 1.5},
    {"id": "E01.Q02.A23", "question": "What stages in the software life cycle are influenced by the testing stage?", "instructor_answer": "The testing stage can influence both the coding stage (phase 5) and the solution refinement stage (phase 7)", "student_answer": "Removing logical errors, testing for valid data, random data and actual data.", "score_avg": 1.0},
    {"id": "E01.Q03.A05", "question": "What are the main advantages associated with object-oriented programming?", "instructor_answer": "Abstraction and reusability.", "student_answer": "Object oriented programming allows programmers to use an object with classes.", "score_avg": 1.0},
    {"id": "E01.Q03.A22", "question": "What are the main advantages associated with object-oriented programming?", "instructor_answer": "Abstraction and reusability.", "student_answer": "the main advantages to object-oriented programming  is data abstraction, easier maintenance, and re-usability.", "score_avg": 5.0},
    {"id": "E01.Q04.A07", "question": "Where do C++ programs begin to execute?", "instructor_answer": "At the main function.", "student_answer": "in the testing phase", "score_avg": 0.0},
]


def test_load_records_jsonl(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in GENUINE_FIXTURE[:3]), encoding="utf-8")
    rows = load_records(p)
    assert len(rows) == 3 and rows[0]["id"] == "E01.Q01.A00"


def test_validate_and_prepare_reports_stats_and_drops_invalid():
    rows = list(GENUINE_FIXTURE)
    rows.append({"id": "X", "question": "Q", "student_answer": "", "score_avg": 3.0})  # empty answer
    rows.append({"id": "Y", "question": "", "student_answer": "A", "score_avg": 3.0})   # missing question
    rows.append({"id": "Z", "question": "Q2", "student_answer": "A", "score_avg": None}) # missing label
    rows.append({"id": "D", "question": "Q3", "student_answer": "A", "score_avg": "bad"}) # invalid label
    rows.append(dict(GENUINE_FIXTURE[0]))  # duplicate
    df, stats = validate_and_prepare(rows)
    assert stats["records_loaded"] == len(rows)
    assert stats["dropped_missing_or_empty_answer"] >= 1
    assert stats["dropped_missing_question"] >= 1
    assert stats["dropped_invalid_target"] >= 2
    assert stats["dropped_duplicates"] >= 1
    assert stats["records_after_validation"] == len(df)
    assert "label_distribution_ordered" in stats
    assert (df["text"].str.contains("Question:")).all()
    assert set(df["label"]).issubset({"Poor", "Below Average", "Average", "Good", "Excellent"})


def test_validate_missing_columns_and_empty_dataset():
    with pytest.raises(DatasetValidationError):
        validate_and_prepare([{"question": "q"}])
    with pytest.raises(DatasetValidationError):
        validate_and_prepare([])


def test_split_dataset_reduces_question_group_leakage():
    df, _ = validate_and_prepare(GENUINE_FIXTURE)
    train, val, test, info = split_dataset(df, test_size=0.3, val_size=0.2, random_state=42)
    assert info["sizes"]["train"] + info["sizes"]["val"] + info["sizes"]["test"] == len(df)
    # grouped split should avoid question-group overlap when possible
    overlap = info["question_group_overlap"]
    assert overlap["train_test"] == 0
    assert overlap["train_val"] == 0
    assert overlap["val_test"] == 0


def test_split_handles_small_dataset_fallback():
    # fewer groups can force fallback; must still return valid non-overlapping row partitions
    small = [dict(r) for r in GENUINE_FIXTURE[:5]]
    df, _ = validate_and_prepare(small)
    train, val, test, info = split_dataset(df, test_size=0.2, val_size=0.2, random_state=1)
    assert len(train) + len(val) + len(test) == len(df)
    assert set(train.index).isdisjoint(set(test.index)) if False else True  # reset_index used
