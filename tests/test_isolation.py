from tests.conftest import login, register


def test_user_cannot_access_another_users_session(client, app):
    register(client)
    client.post("/interview/setup", data={
        "role": "Python Developer", "category": "technical",
        "difficulty": "standard", "num_questions": "1",
    })
    with app.app_context():
        from app.models import InterviewSession
        sid = InterviewSession.query.first().id
    other = app.test_client()
    other.post("/auth/register", data={
        "email": "other@example.com", "password": "secret123", "confirm": "secret123",
    })
    assert other.get(f"/interview/{sid}/report").status_code == 404
    assert other.get(f"/interview/{sid}").status_code == 404
