from tests.conftest import login, register


def test_register_login_logout(client):
    rv = register(client)
    assert b"Profile" in rv.data or rv.status_code == 200
    client.get("/auth/logout", follow_redirects=True)
    rv = login(client)
    assert b"Dashboard" in rv.data
    rv = client.get("/auth/logout", follow_redirects=True)
    assert b"Sign in" in rv.data


def test_duplicate_registration(client):
    register(client, email="dup@example.com")
    client.get("/auth/logout", follow_redirects=True)
    rv = register(client, email="dup@example.com")
    assert b"already exists" in rv.data


def test_invalid_login(client):
    rv = login(client, email="nouser@example.com", password="wrongpass")
    assert b"Invalid" in rv.data


def test_protected_access(client):
    rv = client.get("/profile/", follow_redirects=True)
    assert b"Sign in" in rv.data
