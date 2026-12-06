"""Google OIDC structure + safe linking + no token storage (mocked; no real Google)."""
import pytest

from app.extensions import db, oauth
from app.models.user import User
from app.routes.auth import _safe_next


def _register_password(client, email):
    client.post("/auth/register", data={"email": email, "password": "secret123", "confirm": "secret123"}, follow_redirects=True)
    client.get("/auth/logout", follow_redirects=True)


def test_safe_next(app):
    app.config['SERVER_NAME']='localhost'
    with app.app_context():
        with app.test_request_context():
            assert _safe_next("https://evil.com").endswith("dashboard/")
            assert _safe_next("//evil.com").endswith("dashboard/")
            assert _safe_next("/interview/1") == "/interview/1"
            assert _safe_next(None).endswith("dashboard/")


def test_google_unconfigured_honest(client, app):
    app.config["GOOGLE_OAUTH_CONFIGURED"] = False
    r = client.get("/auth/google/login", follow_redirects=False)
    assert r.status_code in (301, 302)
    # existing password login still available
    assert client.get("/auth/login").status_code == 200


def test_oauth_cancellation(client, app):
    app.config["GOOGLE_OAUTH_CONFIGURED"] = True
    app.config["GOOGLE_CLIENT_ID"] = "x"
    app.config["GOOGLE_CLIENT_SECRET"] = "y"
    r = client.get("/auth/google/callback?error=access_denied", follow_redirects=False)
    assert r.status_code in (301, 302) and r.headers["Location"].endswith("/auth/login")


def test_oauth_callback_new_user_and_safe_linking(client, app, monkeypatch):
    app.config["GOOGLE_OAUTH_CONFIGURED"] = True
    app.config["GOOGLE_CLIENT_ID"] = "x"
    app.config["GOOGLE_CLIENT_SECRET"] = "y"
    # existing password user with same verified email
    _register_password(client, "k@example.com")

    token = {"id_token": "IDTOKEN", "userinfo": {"sub": "google-sub-123", "email": "k@example.com",
                                                  "email_verified": True, "name": "K"}}
    monkeypatch.setattr(oauth.google, "authorize_access_token", lambda *a, **k: token)
    monkeypatch.setattr(oauth.google, "userinfo", lambda *a, **k: token["userinfo"])

    with client.session_transaction() as s:
        s["google_oauth_nonce"] = "n"

    r = client.get("/auth/google/callback", follow_redirects=False)
    assert r.status_code in (301, 302) and r.headers["Location"].endswith("/dashboard/")
    with app.app_context():
        u = User.query.filter_by(email="k@example.com").first()
        assert u.google_sub == "google-sub-123"  # safe linking on VERIFIED email
        # no Google token stored
        assert not hasattr(u, "google_access_token")
        # password still intact
        assert u.check_password("secret123")


def test_oauth_callback_unverified_email_not_linked(client, app, monkeypatch):
    app.config["GOOGLE_OAUTH_CONFIGURED"] = True
    app.config["GOOGLE_CLIENT_ID"] = "x"
    app.config["GOOGLE_CLIENT_SECRET"] = "y"
    _register_password(client, "k@example.com")
    token = {"id_token": "x", "userinfo": {"sub": "g", "email": "k@example.com", "email_verified": False}}
    monkeypatch.setattr(oauth.google, "authorize_access_token", lambda *a, **k: token)
    monkeypatch.setattr(oauth.google, "userinfo", lambda *a, **k: token["userinfo"])
    with client.session_transaction() as s:
        s["google_oauth_nonce"] = "n"
    r = client.get("/auth/google/callback", follow_redirects=False)
    assert r.headers["Location"].endswith("/auth/login")
    with app.app_context():
        assert User.query.filter_by(email="k@example.com").first().google_sub is None


def test_oauth_failed_authentication(client, app, monkeypatch):
    app.config["GOOGLE_OAUTH_CONFIGURED"] = True
    app.config["GOOGLE_CLIENT_ID"] = "x"
    app.config["GOOGLE_CLIENT_SECRET"] = "y"
    def boom(*a, **k): raise RuntimeError("invalid id_token")
    monkeypatch.setattr(oauth.google, "authorize_access_token", boom)
    with client.session_transaction() as s:
        s["google_oauth_nonce"] = "n"
    r = client.get("/auth/google/callback", follow_redirects=False)
    assert r.headers["Location"].endswith("/auth/login")


def test_login_and_register_have_google_button(client, app):
    for path in ("/auth/login", "/auth/register"):
        body = client.get(path).get_data(as_text=True)
        assert "Continue with Google" in body and "/auth/google/login" in body
        assert "GOOGLE_CLIENT_SECRET" not in body  # secret never in template
