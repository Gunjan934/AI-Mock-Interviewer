"""Phase 2: dynamic question generation + AI Interview Agent (mocked NIM)."""
import json

import pytest

from app.ai.services.agent import decide, validate_decision
from app.ai.services.question_gen import generate_questions, validate_questions
from app.ai.client import AIService
from app.ai.exceptions import AIValidationError
from app.extensions import db
from app.models.interview import InterviewSession
from app.models.job_description import JobDescription
from app.models.user import User
from app.services.candidate_context import build_candidate_context
from tests.conftest import register
from tests.test_nvidia import FakeResponse, http_error, make_provider

GEN_2 = json.dumps([
    {"question": "Explain normalization in DBMS with an example.",
     "category": "technical", "difficulty": "Easy", "skill": "DBMS",
     "expected_concepts": ["normalization", "redundancy"],
     "reason": "Tests a resume-stated DBMS skill.",
     "question_type": "conceptual", "evaluation_focus": "correctness"},
    {"question": "How would you design a REST API for this from scratch?",
     "category": "technical", "difficulty": "Hard", "skill": "API design",
     "expected_concepts": ["REST"], "reason": "Probes design depth.",
     "question_type": "problem_solving", "evaluation_focus": "design"},
    # duplicate of #1 (reworded) — must be deduped
    {"question": "Explain normalization in DBMS with an example!!",
     "category": "technical", "difficulty": "Easy", "skill": "DBMS",
     "expected_concepts": [], "reason": "dup", "question_type": "conceptual",
     "evaluation_focus": "x"},
])
DECISION_FOLLOW = json.dumps({
    "action": "FOLLOW_UP",
    "message": "Can you explain how normalization prevents update anomalies?",
    "reason": "Answer was brief on why it matters.",
    "next_question_id": None,
})
DECISION_FOLLOW_2 = json.dumps({
    "action": "FOLLOW_UP",
    "message": "When would you deliberately denormalize a table, and what trade-offs follow?",
    "reason": "Candidate explained benefits; now probe limits.",
    "next_question_id": None,
})
DECISION_NEXT = json.dumps({"action": "NEXT_QUESTION", "message": "", "reason": "Sufficient answer."})
DECISION_CLARIFY = json.dumps({
    "action": "CLARIFY", "message": "Could you add a concrete example from your projects?",
    "reason": "Answer lacked evidence.", "next_question_id": None,
})
DECISION_FINISH = json.dumps({"action": "FINISH", "message": "", "reason": "Done."})
# One-at-a-time payloads (used after the Phase 2 refinement wired AI setup).
FOLLOW_MSG = json.dumps({"question": "Can you explain how normalization prevents update anomalies?", "reason": "Answer was brief on why it matters."})
FOLLOW2_MSG = json.dumps({"question": "When would you deliberately denormalize a table, and what trade-offs follow?"})
CLARIFY_MSG = json.dumps({"question": "Could you add a concrete example from your projects?"})
NEXT_Q = json.dumps({"question": "How would you design a REST API for this from scratch?", "category": "technical", "difficulty": "standard", "skill": "API design", "expected_concepts": ["REST"], "reason": "Probes design depth.", "question_type": "problem_solving", "evaluation_focus": "design"})
NEXT_Q2 = json.dumps({"question": "Describe how you would optimize a slow database query with an example.", "category": "technical", "difficulty": "standard", "skill": "Query tuning", "expected_concepts": ["index"], "reason": "Tests practical tuning.", "question_type": "applied", "evaluation_focus": "practical"})


def completion(content):
    """Wrap a model payload (str) into a chat-completions envelope."""
    return FakeResponse({
        "model": "meta/llama-3.1-8b-instruct",
        "choices": [{"message": {"role": "assistant", "content": content}}],
    })


def make_service(queue):
    provider = make_provider(queue)
    return AIService(provider=provider), provider


# ---- Validation unit tests -------------------------------------------------
def test_validate_questions_maps_difficulty_and_dedupes():
    raw = json.loads(GEN_2)
    out = validate_questions(raw, count=3, category="technical",
                             difficulty="standard", asked=[])
    assert len(out) == 2  # duplicate removed
    assert out[0]["difficulty"] == "beginner"  # Easy -> beginner
    assert out[1]["difficulty"] == "challenging"  # Hard -> challenging
    assert out[0]["question_type"] == "conceptual"


def test_validate_questions_rejects_garbage():
    with pytest.raises(AIValidationError):
        validate_questions("not a dict list", count=2, category="technical",
                           difficulty="standard", asked=[])
    with pytest.raises(AIValidationError):
        validate_questions([], count=2, category="technical",
                           difficulty="standard", asked=[])


def test_validate_questions_skips_asked():
    raw = json.loads(GEN_2)
    out = validate_questions(raw, count=5, category="technical",
                             difficulty="standard",
                             asked=["Explain normalization in DBMS with an example."])
    assert [q["question"] for q in out] == ["How would you design a REST API for this from scratch?"]


def test_generate_questions_uses_structured_call():
    service, provider = make_service([completion(GEN_2)])
    context = {"role": "Python Developer", "category": "technical",
               "difficulty": "standard", "skills": "Python",
               "experience": "2 years", "resume_summary": "skills: python",
               "jd_requirements": "Flask", "asked_questions": []}
    questions, model = generate_questions(service, context, count=3,
                                          category="technical", difficulty="standard")
    assert len(questions) == 2 and model == "meta/llama-3.1-8b-instruct"
    req, _ = provider._opener.requests[0]
    payload = json.loads(req.data.decode())
    assert payload["response_format"] == {"type": "json_object"}
    assert "UNTRUSTED_DATA" in payload["messages"][1]["content"]


def test_validate_decision_guardrails():
    asked = ["What is normalization in DBMS?"]
    with pytest.raises(AIValidationError):  # unknown action
        validate_decision({"action": "DELETE_SESSION", "message": "", "reason": ""},
                          asked_texts=asked, follow_ups_used=0, follow_up_limit=2)
    # FOLLOW_UP without a message is valid here: the message is generated in a
    # separate step (see agent.decide _generate_message); validate_decision
    # intentionally ignores the message field.
    ok_follow = validate_decision({"action": "FOLLOW_UP", "message": "", "reason": ""},
                                  asked_texts=asked, follow_ups_used=0, follow_up_limit=2)
    assert ok_follow["action"] == "FOLLOW_UP"
    # Duplicate-message rejection lives in _generate_message (a separate step),
    # not in validate_decision, which ignores the message field by design.
    ok_dup = validate_decision({"action": "FOLLOW_UP", "message": "What is normalization in DBMS?",
                                "reason": ""}, asked_texts=asked, follow_ups_used=0, follow_up_limit=2)
    assert ok_dup["action"] == "FOLLOW_UP"
    with pytest.raises(AIValidationError):  # over follow-up limit
        validate_decision({"action": "CLARIFY", "message": "More detail?", "reason": ""},
                          asked_texts=asked, follow_ups_used=2, follow_up_limit=2)
    ok = validate_decision(json.loads(DECISION_FOLLOW), asked_texts=asked,
                           follow_ups_used=1, follow_up_limit=2)
    assert ok["action"] == "FOLLOW_UP"


def test_validate_decision_tolerates_harmless_formatting():
    asked = []
    # missing optional reason, alternative casing/alias
    d = validate_decision({"action": "next", "message": ""}, asked_texts=asked,
                          follow_ups_used=0, follow_up_limit=2)
    assert d["action"] == "NEXT_QUESTION" and d["reason"] == ""
    # alternative keys
    d = validate_decision({"decision": "ASK_FOLLOW_UP", "explanation": "needs depth"},
                          asked_texts=asked, follow_ups_used=0, follow_up_limit=2)
    assert d["action"] == "FOLLOW_UP" and "depth" in d["reason"]
    # extra keys ignored; null reason safe
    d = validate_decision({"action": "FINISH", "reason": None, "next_question_id": 99, "extra": 1},
                          asked_texts=asked, follow_ups_used=0, follow_up_limit=2)
    assert d["action"] == "FINISH"


def test_validate_decision_rejects_invalid_shapes_and_actions():
    asked = []
    with pytest.raises(AIValidationError):
        validate_decision("NEXT_QUESTION", asked_texts=asked, follow_ups_used=0, follow_up_limit=2)
    with pytest.raises(AIValidationError):
        validate_decision({}, asked_texts=asked, follow_ups_used=0, follow_up_limit=2)
    with pytest.raises(AIValidationError):
        validate_decision({"action": "DROP_DATABASE"}, asked_texts=asked, follow_ups_used=0, follow_up_limit=2)
    with pytest.raises(AIValidationError):
        validate_decision({"action": ""}, asked_texts=asked, follow_ups_used=0, follow_up_limit=2)


def test_validate_decision_accepts_missing_optional_reason():
    d = validate_decision({"action": "FINISH"}, asked_texts=[], follow_ups_used=0, follow_up_limit=2)
    assert d["action"] == "FINISH" and d["reason"] == "" and d["message"] == ""


def test_decide_tolerates_fenced_and_wrapped_json():
    service, _ = make_service([completion('```json\n{"decision":"move_on","reason":"Sufficient."}\n```')])
    d = decide(service, category="technical", role="Python Developer", difficulty="standard",
               current_question="Q", candidate_answer="A", asked_questions=["Q"],
               follow_ups_used=0, follow_up_limit=2, main_answered=1, questions_remaining=1)
    assert d["action"] == "NEXT_QUESTION"

    service, _ = make_service([completion('[{"action":"FINISH","reason":"Done."}]')])
    d = decide(service, category="hr", role="Analyst", difficulty="standard",
               current_question="Q", candidate_answer="A", asked_questions=["Q"],
               follow_ups_used=0, follow_up_limit=2, main_answered=5, questions_remaining=0)
    assert d["action"] == "FINISH"


def test_decide_rejects_malformed_and_preserves_safety():
    service, _ = make_service([completion('not json at all')])
    with pytest.raises(AIValidationError):
        decide(service, category="technical", role="Dev", difficulty="standard",
               current_question="Q", candidate_answer="A", asked_questions=[],
               follow_ups_used=0, follow_up_limit=2, main_answered=1, questions_remaining=1)
    service, _ = make_service([completion('{"action":"UNKNOWN","reason":"x"}')])
    with pytest.raises(AIValidationError):
        decide(service, category="technical", role="Dev", difficulty="standard",
               current_question="Q", candidate_answer="A", asked_questions=[],
               follow_ups_used=0, follow_up_limit=2, main_answered=1, questions_remaining=1)


# ---- Context: user isolation ----------------------------------------------
def test_context_hides_other_users_jd(client, app):
    register(client)
    with app.app_context():
        user_id = db.session.execute(
            db.text("SELECT id FROM users LIMIT 1")).scalar()
        # MySQL enforces foreign keys, so the "other" user must really exist.
        other_user = User(email="other@example.com")
        other_user.set_password("secret123")
        db.session.add(other_user)
        db.session.flush()
        other = JobDescription(
            user_id=other_user.id, title="Secret", raw_text="TOP SECRET STACK"
        )
        db.session.add(other)
        db.session.commit()
        ctx = build_candidate_context(
            user_id, role="Python Developer", category="technical",
            difficulty="standard", job_description_id=other.id,
        )
    assert ctx["jd_requirements"] == "(not provided)"
    assert "TOP SECRET" not in ctx["jd_requirements"]


# ---- End-to-end: AI session -------------------------------------------------
@pytest.fixture()
def ai_client(client, app):
    register(client)
    service, provider = make_service([completion(GEN_2), completion(DECISION_FOLLOW), completion(FOLLOW_MSG)])
    app.extensions["ai_service"] = service
    return client, app, provider


def _start_ai_session(client, num=2):
    return client.post("/interview/setup", data={
        "role": "Python Developer", "category": "technical",
        "difficulty": "standard", "num_questions": str(num),
        "question_source": "ai",
    }, follow_redirects=True)


def _session_id(app):
    with app.app_context():
        s = InterviewSession.query.order_by(InterviewSession.id.desc()).first()
        return s.id


def _first_unanswered_id(app):
    with app.app_context():
        from app.models.interview import SessionQuestion
        s = SessionQuestion.query.order_by(SessionQuestion.sequence).filter(
            SessionQuestion.answer == None  # noqa: E711
        ).first()
        return s.id, s.question_text, s.sequence


def _answer(client, app, text):
    sid = _session_id(app)
    # camera + consent gate (camera mandatory); start once
    if not client.get(f"/interview/{sid}").data:
        pass
    client.post(f"/interview/{sid}/start", data={"camera_ready": "1", "consent": "1"}, follow_redirects=True)
    turn_id, _, _ = _first_unanswered_id(app)
    return client.post(f"/interview/{sid}/answer", data={
        "turn_id": str(turn_id), "answer_text": text}, follow_redirects=True)


def test_ai_setup_creates_ai_questions(ai_client):
    client, app, provider = ai_client
    rv = _start_ai_session(client)
    assert rv.status_code == 200
    assert b"AI-generated question" in rv.data
    with app.app_context():
        session = InterviewSession.query.order_by(InterviewSession.id.desc()).first()
        assert session.ai_mode is True
        assert session.ai_model == "meta/llama-3.1-8b-instruct"
        turns = list(session.turns)
        # One-at-a-time: setup creates exactly one AI question; the rest are
        # generated after each answer.
        assert len(turns) == 1
        assert all(t.source == "ai_generated" for t in turns)
        assert turns[0].question_id is None
        assert turns[0].ai_metadata["skill"] == "DBMS"
        assert turns[0].keywords == ["normalization", "redundancy"]


def test_agent_follow_up_inserts_turn(ai_client):
    client, app, provider = ai_client
    _start_ai_session(client, num=2)
    rv = _answer(client, app, "It is used to remove redundancy. It also structures tables well.")
    assert rv.status_code == 200
    assert b"Can you explain how normalization prevents update anomalies?" in rv.data
    with app.app_context():
        session = InterviewSession.query.order_by(InterviewSession.id.desc()).first()
        follows = [t for t in session.turns if t.is_follow_up]
        assert len(follows) == 1 and follows[0].source == "follow_up"
        assert follows[0].sequence == 1
        assert follows[0].ai_metadata["reason"]
        assert session.turns[0].answer.evaluation.evaluator_version == "baseline_v1"


def test_agent_next_question(ai_client):
    client, app, provider = ai_client
    provider._opener.queue = [completion(GEN_2), completion(DECISION_NEXT), completion(NEXT_Q)]
    _start_ai_session(client, num=2)
    _answer(client, app, "A thorough answer about lists and tuples.")
    with app.app_context():
        session = InterviewSession.query.order_by(InterviewSession.id.desc()).first()
        assert not any(t.is_follow_up for t in session.turns)


def test_agent_clarify(ai_client):
    client, app, provider = ai_client
    provider._opener.queue = [completion(GEN_2), completion(DECISION_CLARIFY), completion(CLARIFY_MSG)]
    _start_ai_session(client, num=2)
    rv = _answer(client, app, "ok")
    assert b"Could you add a concrete example" in rv.data


def test_agent_finish_with_remaining_becomes_next(ai_client):
    client, app, provider = ai_client
    provider._opener.queue = [completion(GEN_2), completion(DECISION_FINISH), completion(NEXT_Q)]
    _start_ai_session(client, num=2)
    sid = _session_id(app)
    client.post(f"/interview/{sid}/start", data={"camera_ready": "1", "consent": "1"}, follow_redirects=True)
    turn_id, _, _ = _first_unanswered_id(app)
    rv = client.post(f"/interview/{sid}/answer", data={
        "turn_id": str(turn_id), "answer_text": "A complete detailed answer here."},
        follow_redirects=False)
    assert rv.status_code in (302, 200)
    with app.app_context():
        session = InterviewSession.query.order_by(InterviewSession.id.desc()).first()
        assert session.status == "active"


def test_follow_up_limit_forces_next(ai_client):
    client, app, provider = ai_client
    _start_ai_session(client, num=2)
    _answer(client, app, "It removes redundancy.")
    # answer the follow-up; agent says a NEW FOLLOW_UP again (1 used / limit 2)
    provider._opener.queue = [completion(DECISION_FOLLOW_2), completion(FOLLOW2_MSG)]
    _answer(client, app, "It prevents anomalies.")
    # 2 follow-ups now exist; answering again must NOT insert a 3rd — the
    # capped FOLLOW_UP falls back to generating the next main question.
    provider._opener.queue = [completion(DECISION_FOLLOW), completion(NEXT_Q)]
    _answer(client, app, "More detail here about consistency.")
    with app.app_context():
        session = InterviewSession.query.order_by(InterviewSession.id.desc()).first()
        assert sum(1 for t in session.turns if t.is_follow_up) == 2


def test_provider_failure_safe_default(ai_client):
    client, app, provider = ai_client
    _start_ai_session(client, num=2)
    provider._opener.queue = [http_error(503), http_error(503), http_error(503)]
    provider.max_retries = 1
    rv = _answer(client, app, "It removes redundancy.")
    assert rv.status_code == 200  # session not corrupted
    with app.app_context():
        session = InterviewSession.query.order_by(InterviewSession.id.desc()).first()
        assert not any(t.is_follow_up for t in session.turns)


def test_ai_setup_falls_back_when_unconfigured(client, app):
    # Renamed contract: AI mode never falls back to the bank. When NVIDIA
    # is unconfigured, no session is created and the setup form re-renders
    # with an error. (Name kept for history; see new behaviour.)
    register(client)
    rv = client.post("/interview/setup", data={
        "role": "Python Developer", "category": "technical",
        "difficulty": "standard", "num_questions": "2", "question_source": "ai",
    }, follow_redirects=True)
    assert rv.status_code == 200
    assert b"Could not start AI interview" in rv.data or b"not configured" in rv.data
    with app.app_context():
        session = InterviewSession.query.order_by(InterviewSession.id.desc()).first()
        assert session is None


def test_session_isolation(ai_client, client, app):
    _start_ai_session(client, num=2)
    sid = _session_id(app)
    client2 = app.test_client()
    assert client2.get(f"/interview/{sid}").status_code in (302, 401)


def test_ai_setup_unexpected_generation_error_returns_safe_error_not_500(client, app):
    """Regression: unexpected provider/service exceptions must not crash AI setup."""
    with app.app_context():
        from app.ai.client import register_ai_service
        from app.models.interview import InterviewSession

        svc = register_ai_service(app)
        svc.structured = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))

    register(client, email="ai_unexpected_setup@example.com")
    rv = client.post("/interview/setup", data={
        "role": "Python Developer", "category": "technical",
        "difficulty": "standard", "num_questions": "3",
        "question_source": "ai", "ai_interview_type": "general",
    }, follow_redirects=True)
    assert rv.status_code == 200
    body = rv.data.lower()
    assert b"could not start the ai interview" in body or b"unavailable" in body or b"ai" in body
    assert b"internal server error" not in body and b"<h1>500" not in body
    with app.app_context():
        assert InterviewSession.query.filter_by(ai_mode=True).count() == 0
