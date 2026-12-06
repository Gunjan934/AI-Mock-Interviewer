import os
import tempfile

import pytest
from sqlalchemy.engine import make_url

from app import create_app
from app.config import Config
from app.extensions import db
from app.seed import seed_questions


def _test_database_uri() -> str:
    """Return the URL of an isolated test database.

    Set TEST_DATABASE_URL in .env to a separate, EMPTY MySQL database to run
    the suite against MySQL (the real application database). Without it the
    suite uses an in-memory SQLite fixture — this is not MySQL verification.
    """
    uri = (os.environ.get("TEST_DATABASE_URL") or "").strip()
    if not uri:
        return "sqlite:///:memory:"
    if not uri.startswith("mysql+pymysql://"):
        raise RuntimeError("TEST_DATABASE_URL must be a mysql+pymysql:// URL.")
    production = make_url(Config.SQLALCHEMY_DATABASE_URI)
    test = make_url(uri)
    if (production.host, production.port, production.database) == (
        test.host, test.port, test.database
    ):
        raise RuntimeError(
            "TEST_DATABASE_URL must point to a SEPARATE database from "
            "DATABASE_URL. The test suite creates and drops tables."
        )
    return uri


class TestConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = _test_database_uri()
    # Keep tests deterministic and isolated from any local .env AI credentials.
    NVIDIA_API_KEY = ""
    NVIDIA_CHAT_MODEL = ""
    AI_ANSWER_EVALUATION = False


@pytest.fixture()
def app():
    app = create_app(TestConfig)
    # Use the app context only for setup/teardown. Holding it open during
    # the test would leak Flask-Login's `g`-cached user across test clients.
    with app.app_context():
        db.create_all()
        seed_questions()
    yield app
    with app.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture()
def client(app):
    return app.test_client()


def register(client, email="test@example.com", password="secret123"):
    return client.post("/auth/register", data={
        "email": email, "password": password, "confirm": password,
    }, follow_redirects=True)


def login(client, email="test@example.com", password="secret123"):
    return client.post("/auth/login", data={"email": email, "password": password},
                       follow_redirects=True)
