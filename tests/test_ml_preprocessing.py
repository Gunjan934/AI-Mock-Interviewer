"""Phase 4: preprocessing and text-representation tests."""
from app.ml.config import score_to_label
from app.ml.preprocessing import build_model_text, is_empty_answer, normalize_text, prepare_record


def test_normalize_text_handles_html_unicode_and_whitespace():
    s = "  A&nbsp;list<br>is <b>mutable</b>.\n\nC++  "
    out = normalize_text(s)
    assert "<br>" not in out and "<b>" not in out
    assert "A list is mutable." in out
    assert "C++" in out
    assert "  " not in out
    assert "mutable ." not in out


def test_normalize_text_preserves_technical_terms_numbers_and_symbols():
    s = "Use O(n log n), C#, .NET, and Python 3.11 for #1."
    out = normalize_text(s)
    for token in ["O(n log n)", "C#", ".NET", "Python", "3.11", "#1"]:
        assert token in out


def test_build_model_text_is_question_aware_and_consistent():
    text = build_model_text(question="What is OOP?", student_answer="Encapsulation and inheritance.")
    assert text == "Question: What is OOP?\nAnswer: Encapsulation and inheritance."
    assert build_model_text(question=None, student_answer="") == "Question: \nAnswer:"


def test_prepare_record_normalizes_and_supports_answer_aliases():
    rec = prepare_record({"id": "x", "question": " Q ", "answer_text": " A <br> B "})
    assert rec["question"] == "Q"
    assert rec["student_answer"] == "A B"
    assert "Question: Q" in rec["text"] and "Answer: A B" in rec["text"]


def test_empty_answer_detection():
    assert is_empty_answer("") is True
    assert is_empty_answer("   ") is True
    assert is_empty_answer(None) is True
    assert is_empty_answer("answer") is False


def test_score_to_label_mapping_is_explicit_and_preserves_boundaries():
    assert score_to_label(0.0) == "Poor"
    assert score_to_label(0.99) == "Poor"
    assert score_to_label(1.0) == "Below Average"
    assert score_to_label(2.5) == "Average"
    assert score_to_label(3.0) == "Good"
    assert score_to_label(4.0) == "Excellent"
    assert score_to_label(5.0) == "Excellent"
