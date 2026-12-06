from tests.conftest import login, register


def test_profile_view_update(client):
    register(client)
    rv = client.get("/profile/")
    assert rv.status_code == 200
    rv = client.post("/profile/edit", data={
        "full_name": "Test User", "phone": "123", "education": "B.Tech",
        "experience_years": "2", "experience_text": "Backend dev",
        "skills": "python, flask, sql", "projects": "p1",
        "certifications": "c1", "preferred_role": "Backend Developer",
        "industry": "IT", "seniority": "mid", "preferred_language": "en",
    }, follow_redirects=True)
    assert b"Test User" in rv.data
    assert b"python" in rv.data
