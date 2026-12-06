"""Camera-mandatory + consent backend gate + duplicate-submission + paste tests."""
import uuid

import pytest

from app.extensions import db
from app.models.interview import STATUS_ACTIVE, STATUS_CREATED, CandidateAnswer, InterviewSession, SessionQuestion


def _make_session(app, user_id, status=STATUS_CREATED):
    with app.app_context():
        s = InterviewSession(user_id=user_id, role="Software Engineer", category="technical",
                             difficulty="standard", num_questions=3, status=status, ai_mode=False)
        db.session.add(s); db.session.flush()
        t = SessionQuestion(session_id=s.id, sequence=0, question_text="What is a list?", keywords=["list"], source="bank")
        db.session.add(t); db.session.commit()
        return s.id, t.id


def _uid(app, email="cam@example.com"):
    with app.app_context():
        from app.models.user import User
        u = User.query.filter_by(email=email).first()
        return u.id


def _register(client, email="cam@example.com"):
    client.post("/auth/register", data={"email": email, "password": "secret123", "confirm": "secret123"}, follow_redirects=True)
    return client


def test_start_blocked_without_camera(client, app):
    _register(client)
    sid, tid = _make_session(app, _uid(app))
    rv = client.post(f"/interview/{sid}/start", data={}, follow_redirects=False)
    assert rv.status_code in (301, 302, 400)
    with app.app_context():
        assert db.session.get(InterviewSession, sid).status == STATUS_CREATED
    # cannot answer while not active
    rv = client.post(f"/interview/{sid}/answer", data={"turn_id": tid, "answer_text": "x"}, follow_redirects=False)
    with app.app_context():
        assert SessionQuestion.query.get(tid).answer is None


def test_start_blocked_without_consent(client, app):
    _register(client)
    sid, tid = _make_session(app, _uid(app))
    rv = client.post(f"/interview/{sid}/start", data={"camera_ready": "1"}, follow_redirects=False)
    with app.app_context():
        assert db.session.get(InterviewSession, sid).status == STATUS_CREATED


def test_start_json_rejects_missing_camera(client, app):
    _register(client)
    sid, tid = _make_session(app, _uid(app))
    rv = client.post(f"/interview/{sid}/start", json={"consent": True}, headers={"X-Requested-With": "XMLHttpRequest"})
    assert rv.status_code == 400
    body = rv.get_json()
    assert body["ok"] is False and body["pending_requirements"]


def test_start_with_camera_and_consent_activates(client, app):
    _register(client)
    sid, tid = _make_session(app, _uid(app))
    rv = client.post(f"/interview/{sid}/start", data={"camera_ready": "1", "consent": "1"}, follow_redirects=False)
    assert rv.status_code in (301, 302, 200)
    with app.app_context():
        s = db.session.get(InterviewSession, sid)
        assert s.status == STATUS_ACTIVE
        assert s.camera_verified_at is not None
        assert s.consent_accepted_at is not None
    # now answer works
    rv = client.post(f"/interview/{sid}/answer", data={"turn_id": tid, "answer_text": "A list is ordered and mutable."}, follow_redirects=False)
    assert rv.status_code in (301, 302, 200)
    with app.app_context():
        assert SessionQuestion.query.get(tid).answer is not None


def test_setup_get_start_does_not_activate_without_camera(client, app):
    _register(client)
    sid, tid = _make_session(app, _uid(app))
    client.get(f"/interview/{sid}/start", follow_redirects=False)
    with app.app_context():
        assert db.session.get(InterviewSession, sid).status == STATUS_CREATED


# ---------- duplicate submission prevention ----------

def test_duplicate_submission_prevented(client, app):
    _register(client)
    sid, tid = _make_session(app, _uid(app), status=STATUS_ACTIVE)
    client.post(f"/interview/{sid}/start", data={"camera_ready": "1", "consent": "1"}, follow_redirects=True)
    key = uuid.uuid4().hex
    data = {"turn_id": tid, "answer_text": "A list is mutable.", "idempotency_key": key}
    client.post(f"/interview/{sid}/answer", data=data, follow_redirects=False)
    # second submit with same key + same turn
    client.post(f"/interview/{sid}/answer", data=data, follow_redirects=False)
    with app.app_context():
        assert CandidateAnswer.query.filter_by(turn_id=tid).count() == 1
        assert CandidateAnswer.query.filter_by(idempotency_key=key).count() == 1


def test_answer_idempotent_retry(client, app):
    _register(client)
    sid, tid = _make_session(app, _uid(app), status=STATUS_ACTIVE)
    client.post(f"/interview/{sid}/start", data={"camera_ready": "1", "consent": "1"}, follow_redirects=True)
    data = {"turn_id": tid, "answer_text": "Answer text."}
    client.post(f"/interview/{sid}/answer", data=data, follow_redirects=False)
    client.post(f"/interview/{sid}/answer", data=data, follow_redirects=False)
    with app.app_context():
        assert CandidateAnswer.query.filter_by(turn_id=tid).count() == 1


# ---------- paste monitoring ----------

def test_paste_event_recorded_not_proof_and_no_clipboard(client, app):
    _register(client)
    sid, tid = _make_session(app, _uid(app), status=STATUS_ACTIVE)
    client.post(f"/interview/{sid}/start", data={"camera_ready": "1", "consent": "1"}, follow_redirects=True)
    import json as _json
    integrity = _json.dumps({"paste_events": [{"timestamp_ms": 111, "clipboard": "SHOULD_NOT_STORE"}], "paste_count": 1})
    client.post(f"/interview/{sid}/answer", data={"turn_id": tid, "answer_text": "typed answer", "integrity_json": integrity}, follow_redirects=False)
    with app.app_context():
        from app.models.interview_monitoring_event import InterviewMonitoringEvent
        rows = InterviewMonitoringEvent.query.filter_by(interview_session_id=sid).all()
        types = {r.event_type for r in rows}
        assert "answer_paste" in types
        # no clipboard contents persisted anywhere
        blob = _json.dumps([r.meta or {} for r in rows])
        assert "SHOULD_NOT_STORE" not in blob
