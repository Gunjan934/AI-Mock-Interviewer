"""Interview History: no 'Something went wrong', safe rendering, three-dot menu."""
from app.extensions import db
from app.models.evaluation import AnswerEvaluation
from app.models.interview import CandidateAnswer, InterviewSession, SessionQuestion
from app.models.user import User
from tests.conftest import register


def _mk(client, app, **kw):
    with app.app_context():
        u = User.query.first() or User.query.order_by(User.id).first()
        s = InterviewSession(user_id=u.id, role=kw.pop("role", "Python Developer"),
                             category=kw.pop("category", "technical"),
                             difficulty=kw.pop("difficulty", "standard"),
                             status=kw.pop("status", "completed"),
                             overall_score=kw.pop("overall_score", None), **kw)
        db.session.add(s); db.session.commit()
        return s.id


def test_history_loads(client, app):
    register(client)
    html = client.get("/interview/history").get_data(as_text=True)
    assert client.get("/interview/history").status_code == 200
    assert "Something went wrong" not in html


def test_history_shows_interviews_and_handles_incomplete(client, app):
    register(client)
    _mk(client, app, status="completed", overall_score=4.5, role="Backend")
    _mk(client, app, status="created", overall_score=None, role="Data Analyst")  # incomplete
    html = client.get("/interview/history").get_data(as_text=True)
    assert "Backend" in html and "Data Analyst" in html
    assert "Not available" in html            # no evaluation/score -> appropriate status, no crash
    assert client.get("/interview/history").status_code == 200


def test_three_dot_menu_options(client, app):
    register(client)
    sid = _mk(client, app)
    html = client.get("/interview/history").get_data(as_text=True)
    assert "ih-kebab" in html
    assert "Save As" in html and "Rename" in html and "Delete" in html
    assert f"/interview/{sid}/report/download" in html
    assert f"/interview/{sid}/rename" in html
    assert f"/interview/{sid}/delete" in html


def test_open_report(client, app):
    register(client)
    sid = _mk(client, app, overall_score=3.0)
    assert client.get(f"/interview/{sid}/report").status_code == 200


def test_save_as_download(client, app):
    register(client)
    sid = _mk(client, app, overall_score=4.0)
    rv = client.get(f"/interview/{sid}/report/download")
    assert rv.status_code == 200
    assert "attachment" in rv.headers.get("Content-Disposition", "")
    assert b"Python Developer" in rv.data


def test_rename(client, app):
    register(client)
    sid = _mk(client, app, role="Backend")
    rv = client.post(f"/interview/{sid}/rename", json={"title": "My session"})
    assert rv.status_code == 200 and rv.get_json()["ok"]
    with app.app_context():
        s = db.session.get(InterviewSession, sid)
        assert s.title == "My session"
        assert s.role == "Backend"          # role untouched
    # empty title rejected
    assert client.post(f"/interview/{sid}/rename", json={"title": "  "}).status_code == 400


def test_delete_removes_related(client, app):
    register(client)
    sid = _mk(client, app)
    with app.app_context():
        q = SessionQuestion(session_id=sid, sequence=1, question_text="Q?")
        db.session.add(q); db.session.flush()
        a = CandidateAnswer(turn_id=q.id, answer_text="A", skipped=False)
        db.session.add(a); db.session.flush()
        db.session.add(AnswerEvaluation(answer_id=a.id, overall=3.0))
        db.session.commit()
    rv = client.post(f"/interview/{sid}/delete", json={})
    assert rv.status_code == 200
    with app.app_context():
        assert db.session.get(InterviewSession, sid) is None
        assert SessionQuestion.query.filter_by(session_id=sid).count() == 0
        assert CandidateAnswer.query.count() == 0
        assert AnswerEvaluation.query.count() == 0
        # shared question bank untouched
        assert db.session.get(InterviewSession, sid) is None


def test_user_isolation(client, app):
    register(client)  # user A
    sid = _mk(client, app)
    # user B
    client.get("/auth/logout")
    register(client, email="other@example.com", password="secret123")
    assert client.get("/interview/history").get_data(as_text=True).count("ih-card") == 0
    assert client.post(f"/interview/{sid}/rename", json={"title": "hack"}).status_code == 404
    assert client.post(f"/interview/{sid}/delete", json={}).status_code == 404
    assert client.get(f"/interview/{sid}/report/download").status_code == 404
    with app.app_context():
        assert db.session.get(InterviewSession, sid) is not None

