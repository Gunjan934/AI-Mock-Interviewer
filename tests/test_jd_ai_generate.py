"""Part 1: no drawer; inline details. Part 2: AI Job Description Generator."""
import pytest

from app.ai.client import AIService
from app.ai.exceptions import AIProviderError
from app.ai.providers.base import ChatResult
from app.extensions import db
from app.models.job_description import JobDescription
from app.services.jd_generation_service import generate_job_description
from tests.conftest import register

JD_TEXT = (
    "Python Developer. We need Python, Flask, SQL. 3 years experience required. "
    "Bachelor degree preferred. Build REST APIs."
)


def _mk_job(client, title="Backend", raw=JD_TEXT):
    return client.post("/jd/", data={"title": title, "raw_text": raw}, follow_redirects=True)


# ---------------- Part 1: drawer removed ----------------
def test_no_drawer_or_overlay(client):
    register(client)
    _mk_job(client)
    html = client.get("/jd/").get_data(as_text=True)
    assert "Job Management" in html
    assert "Manage saved job descriptions and discover relevant job opportunities." in html
    # old drawer/modal completely gone
    for token in ["jd-drawer", "jdOverlay", "jd-overlay", "jd-scroll-lock",
                  "role=\"dialog\"", "aria-modal", "job_description.js"]:
        assert token not in html, token
    # inline expandable details used instead
    assert "<details" in html and "View Details" in html
    assert "jd-inline" in html
    # no grey overlay element
    assert "overlay" not in html.lower() or "no overlay" in html.lower()


def test_job_fields_and_actions_present(client):
    register(client)
    _mk_job(client, title="Senior Backend Python Developer",
            raw="Senior Backend Python Developer\nLocation: Berlin\nJob type: Full-time\nPython, Flask, SQL. 3 years experience. Bachelor degree.")
    html = client.get("/jd/").get_data(as_text=True)
    assert "Senior Backend Python Developer" in html
    assert "Berlin" in html and "Full-time" in html            # location + employment type
    assert "View Details" in html and "Edit" in html and "Delete" in html
    assert "Requirements" in html
    # full description + requirements shown in-page
    assert "Python, Flask, SQL" in html
    # no hardcoded example content
    assert "UI/UX Designer" not in html


def test_no_drawer_javascript_shipped(client):
    register(client)
    html = client.get("/jd/").get_data(as_text=True)
    assert "jd_ai_generate.js" in html
    assert "job_description.js" not in html


# ---------------- Part 1: delete ----------------
def test_delete_job(client, app):
    register(client)
    _mk_job(client)
    with app.app_context():
        jid = JobDescription.query.first().id
        n = JobDescription.query.count()
    rv = client.post(f"/jd/{jid}/delete", follow_redirects=True)
    assert rv.status_code == 200
    with app.app_context():
        assert JobDescription.query.count() == n - 1
        assert db.session.get(JobDescription, jid) is None
        # requirements cascade removed
        from app.models.job_description import JobRequirement
        assert JobRequirement.query.filter_by(job_description_id=jid).count() == 0


def test_delete_requires_post(client, app):
    register(client)
    _mk_job(client)
    with app.app_context():
        jid = JobDescription.query.first().id
    assert client.get(f"/jd/{jid}/delete").status_code == 405
    with app.app_context():
        assert db.session.get(JobDescription, jid) is not None


# ---------------- Part 2: AI generator ----------------
def test_generate_form_present(client):
    register(client)
    html = client.get("/jd/").get_data(as_text=True)
    assert "Save Description" in html
    assert "Generate with AI" in html
    assert "AI Description Prompt" in html
    assert "Example: Create a detailed job description for an AI/ML Engineer with Python, TensorFlow, Machine Learning, Deep Learning, NLP, and 2+ years of experience." in html
    assert 'data-generate-url="/jd/generate"' in html
    assert 'name="csrf_token"' in html
    # AI prompt is NOT a saved field
    assert 'name="aiPrompt"' not in html


def test_generate_endpoint_returns_draft_without_saving(client, app):
    register(client)
    captured = {}

    class FakeProvider:
        configured = True

        def chat(self, messages, **kw):
            captured["messages"] = messages
            return ChatResult(
                content=("Job Title\nPython Developer\n\nRequired Technical Skills\n- Python\n- Flask\n- Django\n- MySQL\n- REST APIs"),
                model="fake", provider="nvidia", usage=None, raw={},
            )

    with app.app_context():
        app.extensions["ai_service"] = AIService(provider=FakeProvider(), fallback_enabled=False)
        before = JobDescription.query.count()

    rv = client.post("/jd/generate", json={"prompt": "Generate a professional job description for a Python Developer with Flask, Django, MySQL, REST APIs, and 2 years of experience."})
    data = rv.get_json()
    assert rv.status_code == 200, data
    assert data["ok"] is True
    desc = data["description"]
    assert "Job Title" in desc and "Python" in desc and "Flask" in desc and "Django" in desc and "MySQL" in desc and "REST APIs" in desc
    # NOT auto-saved
    with app.app_context():
        assert JobDescription.query.count() == before
    # user prompt used as main instruction + wrapped untrusted + system structure
    user_msg = captured["messages"][-1].content
    system_msg = captured["messages"][0].content
    assert "Python Developer with Flask, Django, MySQL, REST APIs" in user_msg
    assert "UNTRUSTED_DATA" in user_msg
    assert "Required Technical Skills" in system_msg and "Preferred Skills" in system_msg
    assert "PRESERVE" in system_msg.upper()


def test_generate_then_manual_save(client, app):
    register(client)

    class FakeProvider:
        configured = True

        def chat(self, messages, **kw):
            return ChatResult(content="Job Title\nPython Developer\n\nRequired Technical Skills\n- Python\n- Flask",
                              model="fake", provider="nvidia", usage=None, raw={})

    with app.app_context():
        app.extensions["ai_service"] = AIService(provider=FakeProvider(), fallback_enabled=False)

    rv = client.post("/jd/generate", json={"prompt": "Python Developer with Flask"})
    generated = rv.get_json()["description"]
    # user edits then saves through EXISTING workflow
    edited = generated + "\n\nAdditional Information: Remote friendly."
    rv = client.post("/jd/", data={"title": "Python Developer", "raw_text": edited + " Padding to exceed fifty characters requirement."},
                     follow_redirects=True)
    assert rv.status_code == 200
    with app.app_context():
        jd = JobDescription.query.order_by(JobDescription.id.desc()).first()
        assert jd is not None and "Additional Information: Remote friendly." in jd.raw_text


def test_generate_validation(client):
    register(client)
    assert client.post("/jd/generate", json={"prompt": ""}).status_code == 400
    assert client.post("/jd/generate", json={"prompt": "ab"}).status_code == 400
    assert client.post("/jd/generate", json={}).status_code == 400
    assert client.post("/jd/generate", json={"prompt": "x" * 5000}).status_code == 400


def test_generate_ai_error_is_clear_and_preserves_nothing(client, app):
    register(client)

    class FailingProvider:
        configured = True

        def chat(self, messages, **kw):
            raise AIProviderError("provider boom", status_code=500, model="x", provider="nvidia")

    with app.app_context():
        app.extensions["ai_service"] = AIService(provider=FailingProvider(), fallback_enabled=False)

    rv = client.post("/jd/generate", json={"prompt": "Python Developer with Flask"})
    data = rv.get_json()
    assert rv.status_code == 502
    assert data["ok"] is False and data["error"]
    # no fallback garbage returned as a description
    assert "AI is temporarily unavailable" not in data.get("description", "")
    assert "description" not in data


def test_generate_not_configured(client, app):
    register(client)
    with app.app_context():
        app.extensions["ai_service"] = AIService(provider=None, fallback_enabled=False)
    rv = client.post("/jd/generate", json={"prompt": "Python Developer with Flask"})
    assert rv.status_code == 502 and rv.get_json()["ok"] is False


def test_generate_requires_login(client):
    rv = client.post("/jd/generate", json={"prompt": "Python Developer with Flask"})
    assert rv.status_code in (302, 401)


def test_generation_service_does_not_save(app):
    class FakeProvider:
        configured = True

        def chat(self, messages, **kw):
            return ChatResult(content="Job Title\nX\n\nRequired Technical Skills\n- Python", model="f", provider="nvidia", usage=None, raw={})

    with app.app_context():
        before = JobDescription.query.count()
        out = generate_job_description("Python role", AIService(provider=FakeProvider(), fallback_enabled=False))
        assert out.startswith("Job Title")
        assert JobDescription.query.count() == before
