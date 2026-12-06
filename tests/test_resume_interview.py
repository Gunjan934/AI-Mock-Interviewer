"""Resume-Based AI Mock Interview (Phase 8) — mocked NIM, no network."""
import json

import pytest

from app.ai.client import AIService
from app.extensions import db
from app.models.interview import InterviewSession, SessionQuestion
from app.models.resume import Resume
from app.services.resume_interview_service import (
    ResumeInsufficientError,
    create_resume_interview_session,
    generate_resume_questions,
)
from tests.conftest import login, register
from tests.test_nvidia import FakeResponse, http_error, make_provider

RESUME_QUESTIONS = [
    {
        "question": "Which programming languages and frameworks have you used in your projects?",
        "category": "technical", "difficulty": "Easy", "skill": "languages",
        "expected_concepts": ["python", "flask", "sql"],
        "reason": "Tests the technologies the candidate lists on the resume.",
        "question_type": "conceptual", "evaluation_focus": "correctness",
    },
    {
        "question": "Describe the architecture of your best project.",
        "category": "project_based", "difficulty": "Hard", "skill": "architecture",
        "expected_concepts": ["architecture", "design"],
        "reason": "Probes project depth.",
        "question_type": "problem_solving", "evaluation_focus": "design",
    },
]

NEXT_Q = {
    "question": "How would you handle debugging a slow query in your system?",
    "category": "technical", "difficulty": "standard", "skill": "query tuning",
    "expected_concepts": ["index", "explain"], "reason": "Tests practical experience.",
    "question_type": "applied", "evaluation_focus": "practical",
}

EVAL_PAYLOAD = {
    "overall_assessment": "Good coverage of resume-relevant topics.",
    "scores": {
        "correctness": {"score": 5, "reason": "Correct."},
        "relevance": {"score": 5, "reason": "Directly answers."},
        "completeness": {"score": 4, "reason": "Decent."},
        "clarity": {"score": 4, "reason": "Clear."},
        "practical_understanding": {"score": 3, "reason": "OK."},
    },
    "strengths": ["Mentions Python usage."],
    "improvements": ["Add concrete examples."],
}

DECISION_NEXT = json.dumps({"action": "NEXT_QUESTION", "message": "", "reason": "Sufficient answer."})


def completion(content):
    return FakeResponse({
        "model": "meta/llama-3.1-8b-instruct",
        "choices": [{"message": {"role": "assistant", "content": content}}],
    })


def completion_questions(items):
    return completion(json.dumps(items))


def _make_resume(user_id, **kw):
    r = Resume(
        user_id=user_id, filename=kw.get("filename", "resume.pdf"),
        stored_filename="abc123.pdf", file_size=2048, status=kw.get("status", "parsed"),
        raw_text=kw.get("raw_text", "Name: Jane Doe\nSkills: python, flask, sql\nEducation: B.Tech CS\nExperience: 2 years"),
    )
    db.session.add(r)
    db.session.commit()
    return r.id


def _user_id(app):
    with app.app_context():
        return db.session.execute(db.text("SELECT id FROM users LIMIT 1")).scalar()


def _latest_session_id(app):
    with app.app_context():
        s = InterviewSession.query.order_by(InterviewSession.id.desc()).first()
        return s.id if s else None


# ---- Setup page -------------------------------------------------------------
def test_setup_page_renders(client, app):
    register(client)
    with app.app_context():
        rid = _make_resume(_user_id(app))
    rv = client.get(f"/resume/{rid}/interview/setup")
    assert rv.status_code == 200
    assert b"Resume-Based Interview" in rv.data
    assert b"Start Resume-Based Interview" in rv.data


def test_setup_page_missing_resume_404(client):
    register(client)
    assert client.get("/resume/999/interview/setup").status_code == 404


# ---- Session creation (route, mocked NIM) -----------------------------------
def test_interview_setup_creates_session(client, app):
    register(client)
    with app.app_context():
        rid = _make_resume(_user_id(app))
    app.extensions["ai_service"] = AIService(
        provider=make_provider([completion_questions(RESUME_QUESTIONS)])
    )
    rv = client.post(
        f"/resume/{rid}/interview/setup",
        data={"interview_type": "technical", "difficulty": "standard", "num_questions": "5"},
        follow_redirects=False,
    )
    assert rv.status_code == 302
    sid = _latest_session_id(app)
    with app.app_context():
        session = InterviewSession.query.filter_by(id=sid).first()
        assert session is not None
        assert session.ai_mode is True
        assert session.ai_interview_type == "resume"
        assert session.num_questions == 5
        assert session.status == "created"
        turns = list(session.turns)
        assert len(turns) == 2
        assert all(t.source == SessionQuestion.SOURCE_AI for t in turns)
        assert turns[0].question_id is None
        assert turns[0].ai_metadata["skill"] == "languages"
        assert turns[0].keywords == ["python", "flask", "sql"][:6]


def test_interview_setup_invalid_type_flash(client, app):
    register(client)
    with app.app_context():
        rid = _make_resume(_user_id(app))
    app.extensions["ai_service"] = AIService(provider=make_provider([completion_questions(RESUME_QUESTIONS)]))
    rv = client.post(f"/resume/{rid}/interview/setup", data={"interview_type": "not_a_type"}, follow_redirects=True)
    assert rv.status_code == 200
    assert b"valid interview type" in rv.data
    with app.app_context():
        assert InterviewSession.query.filter_by(ai_mode=True).count() == 0


def test_ai_invalid_output_no_session(client, app):
    register(client)
    with app.app_context():
        rid = _make_resume(_user_id(app))
    app.extensions["ai_service"] = AIService(provider=make_provider([completion("not json")]))
    rv = client.post(f"/resume/{rid}/interview/setup", data={"interview_type": "technical"}, follow_redirects=True)
    assert rv.status_code == 200
    assert b"Model response was not valid JSON" in rv.data or b"AI question generation" in rv.data
    with app.app_context():
        assert InterviewSession.query.filter_by(ai_mode=True).count() == 0


def test_ai_provider_error_no_session(client, app):
    register(client)
    with app.app_context():
        rid = _make_resume(_user_id(app))
    app.extensions["ai_service"] = AIService(
        provider=make_provider([http_error(401)])
    )
    app.extensions["ai_service"].provider.max_retries = 1
    rv = client.post(f"/resume/{rid}/interview/setup", data={"interview_type": "technical"}, follow_redirects=True)
    assert rv.status_code == 200
    assert b"unavailable right now" in rv.data
    with app.app_context():
        assert InterviewSession.query.filter_by(ai_mode=True).count() == 0


def test_insufficient_resume_info(client, app):
    register(client)
    with app.app_context():
        user_id = _user_id(app)
        r = Resume(user_id=user_id, filename="x.pdf", stored_filename="y.pdf", status="uploaded")
        db.session.add(r)
        db.session.commit()
        rid = r.id
    app.extensions["ai_service"] = AIService(provider=make_provider([
        completion(json.dumps({"questions": [], "message": "Too little information in your resume to ask questions."})),
    ]))
    rv = client.post(f"/resume/{rid}/interview/setup", data={"interview_type": "technical"}, follow_redirects=True)
    assert rv.status_code == 200
    assert b"more complete resume" in rv.data or b"Too little information" in rv.data
    with app.app_context():
        assert InterviewSession.query.filter_by(ai_mode=True).count() == 0


# ---- Service unit tests ------------------------------------------------------
def test_generate_resume_questions_unit(client, app):
    register(client)
    with app.app_context():
        service = AIService(provider=make_provider([completion_questions(RESUME_QUESTIONS)]))
        questions, message = generate_resume_questions(
            service, {"resume_summary": "", "skills": "python"},
            count=3, difficulty="standard", interview_type="technical",
        )
        assert len(questions) == 2
        assert message == ""
        assert questions[0]["skill"] == "languages"


def test_create_resume_interview_session_unit(client, app):
    register(client)
    with app.app_context():
        user_id = _user_id(app)
        rid = _make_resume(user_id)
        resume = db.session.get(Resume, rid)
        app.extensions["ai_service"] = AIService(
            provider=make_provider([completion_questions(RESUME_QUESTIONS)])
        )
        session = create_resume_interview_session(
            resume, count=5, difficulty="standard", interview_type="technical",
        )
        assert session.ai_mode is True
        assert session.ai_interview_type == "resume"
        assert session.user_id == resume.user_id
        assert len(session.turns) == 2


def test_create_resume_interview_session_insufficient(client, app):
    register(client)
    with app.app_context():
        user_id = _user_id(app)
        r = Resume(user_id=user_id, filename="a.pdf", stored_filename="b.pdf", status="uploaded")
        db.session.add(r)
        db.session.commit()
        resume = db.session.get(Resume, r.id)
        app.extensions["ai_service"] = AIService(provider=make_provider([]))
        with pytest.raises(ResumeInsufficientError):
            create_resume_interview_session(resume, count=2)


# ---- Ownership / auth --------------------------------------------------------
def test_resume_ownership_validation(client, app):
    register(client)  # user A
    with app.app_context():
        user_id = _user_id(app)
        rid = _make_resume(user_id)
    client2 = app.test_client()
    register(client2, email="someone_else@example.com")
    login(client2, email="someone_else@example.com", password="secret123")
    rv = client2.post(f"/resume/{rid}/interview/setup", data={"interview_type": "technical"})
    assert rv.status_code == 404
    rv = client2.get(f"/resume/{rid}/interview/setup")
    assert rv.status_code == 404


def test_anonymous_cannot_start_resume_interview(app):
    # A fresh client is not logged in (auth.register logs the user in by design).
    rv = app.test_client().post("/resume/999/interview/setup", data={"interview_type": "technical"})
    assert rv.status_code in (302, 401)


# ---- End-to-end: answer submission + AI evaluation reuse --------------------
def test_answer_submission_creates_ai_evaluation(client, app):
    register(client)
    with app.app_context():
        rid = _make_resume(_user_id(app))
    app.extensions["ai_service"] = AIService(provider=make_provider([
        completion_questions(RESUME_QUESTIONS),          # question generation
        completion(json.dumps(EVAL_PAYLOAD)),            # AI answer evaluation
        completion(DECISION_NEXT),                       # agent decision
        completion(json.dumps(NEXT_Q)),                  # next question
    ]))
    app.config["AI_ANSWER_EVALUATION"] = True  # TestConfig disables it by default
    rv = client.post(f"/resume/{rid}/interview/setup", data={"interview_type": "technical", "num_questions": "2"}, follow_redirects=True)
    assert rv.status_code == 200  # setup → /interview/<id>/start → room
    sid = _latest_session_id(app)
    # Camera + consent gate: start requires explicit camera_ready + consent.
    client.post(f"/interview/{sid}/start", data={"camera_ready": "1", "consent": "1"}, follow_redirects=True)
    with app.app_context():
        turn_id = SessionQuestion.query.filter_by(session_id=sid, is_follow_up=False).order_by(SessionQuestion.sequence).first().id
    rv = client.post(
        f"/interview/{sid}/answer",
        data={"turn_id": str(turn_id), "answer_text": "I have used Python extensively in my projects at my previous job."},
        follow_redirects=True,
    )
    assert rv.status_code == 200
    with app.app_context():
        session = InterviewSession.query.filter_by(id=sid).first()
        first_turn = SessionQuestion.query.filter_by(session_id=sid, sequence=0).first()
        assert first_turn.answer is not None
        assert first_turn.answer.evaluation is not None
        assert first_turn.answer.evaluation.evaluator_version == "ai_v1"
        assert first_turn.answer.evaluation.overall is not None


# ---- Regression: existing general interview flow still works ------------------
def test_general_interview_setup_still_works(client, app):
    register(client)
    rv = client.post("/interview/setup", data={
        "role": "Python Developer", "category": "technical",
        "difficulty": "standard", "num_questions": "2", "question_source": "bank",
    }, follow_redirects=True)
    assert rv.status_code == 200
    with app.app_context():
        session = InterviewSession.query.order_by(InterviewSession.id.desc()).first()
        assert session is not None and session.ai_mode is False
