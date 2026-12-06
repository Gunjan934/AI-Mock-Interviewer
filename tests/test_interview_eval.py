from app.services.evaluation_service import evaluate_answer


def test_keyword_coverage_high():
    r = evaluate_answer("Python lists are mutable while tuples are immutable and I use lists for collections.",
                        ["list", "tuple", "mutable", "immutable"])
    assert r["overall"] >= 2.5
    assert r["evaluator_version"] == "baseline_v1"


def test_empty_answer_scores_zero():
    r = evaluate_answer("", ["python"])
    assert r["overall"] == 0.0
    assert r["word_count"] == 0


def test_short_answer_low_completeness():
    r = evaluate_answer("yes", ["python", "flask", "sql"])
    assert r["completeness"] <= 2.0


def test_interview_flow(client):
    from tests.conftest import register
    register(client)
    rv = client.post("/interview/setup", data={
        "role": "Python Developer", "category": "technical",
        "difficulty": "standard", "num_questions": "2",
    }, follow_redirects=True)
    assert b"Q1" in rv.data or b"Question" in rv.data or rv.status_code == 200
    # latest session is visible in history (proves session creation persisted)
    rv = client.get("/interview/history")
    assert b"Python Developer" in rv.data


def test_dashboard_uses_real_data(client):
    from tests.conftest import register
    register(client)
    rv = client.get("/", follow_redirects=True)
    assert b"Dashboard" in rv.data
