"""Isolated tests for the Career Guidance Chatbot.

Uses the project's app/client fixtures and the existing mocked NVIDIA provider.
No live network calls and no production database access.
"""
import json

import pytest

from app.ai.client import AIService
from app.ai.exceptions import AIConnectionError, AIInvalidResponseError
from app.career_guidance.services.context_service import build_chat_context
from app.extensions import db
from app.models.career_guidance import CareerConversation, CareerMessage
from app.models.profile import CandidateProfile
from app.models.resume import Resume
from app.models.user import User
from app.nlp.similarity import distance_to_similarity
from app.services.evaluation_service import evaluate_answer
from tests.conftest import login, register
from tests.test_nvidia import FakeResponse, make_provider


def _payload(text):
    return {
        "id": "chatcmpl-career-test",
        "model": "meta/llama-3.1-8b-instruct",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }


def _inject_ai(app, queue):
    provider = make_provider(queue)
    service = AIService(provider=provider)
    app.extensions["ai_service"] = service
    return provider


def _new_conversation(client):
    response = client.post("/career-guidance/conversations")
    assert response.status_code == 201
    return response.get_json()["conversation"]["id"]


def _create_user(email, skills):
    user = User(email=email)
    user.set_password("secret123")
    db.session.add(user)
    db.session.flush()
    db.session.add(CandidateProfile(user_id=user.id, skills=skills,
                                    preferred_role="Backend Developer"))
    db.session.flush()
    return user


# ---- 1-2. Access control ---------------------------------------------------
def test_chat_requires_authentication(client):
    response = client.get("/career-guidance/")
    assert response.status_code == 302
    assert "/auth/login" in response.headers["Location"]


def test_authenticated_user_can_open_chat(client):
    register(client)
    login(client)
    response = client.get("/career-guidance/")
    assert response.status_code == 200
    assert b"Build a clearer career direction." in response.data
    assert b"Your personal career mentor" in response.data
    # Green "Ready to help" when the advisor is configured, otherwise an
    # honest unavailability indicator — never a fake claim.
    assert (b"Ready to help" in response.data or b"AI unavailable" in response.data)
    # The three reference-style starter prompts are present and clickable.
    for starter in (
        b"Explore career paths based on my skills",
        b"Analyze my resume and identify skill gaps",
        b"Create a personalized learning roadmap",
    ):
        assert starter in response.data


# ---- 3-5. Messaging and provider handling ---------------------------------
def test_authenticated_user_can_send_message(app, client):
    register(client)
    login(client)
    provider = _inject_ai(app, [FakeResponse(_payload("A practical answer with bullet points."))])
    conversation_id = _new_conversation(client)

    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "Explore career paths for my skills"},
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["ok"] is True
    assert body["assistant_message"]["content"] == "A practical answer with bullet points."
    assert body["intent"] == "career_paths"
    assert provider._opener.requests  # NIM provider was actually invoked

    detail = client.get(f"/career-guidance/conversations/{conversation_id}").get_json()
    assert [m["role"] for m in detail["conversation"]["messages"]] == ["user", "assistant"]


def test_empty_messages_are_rejected(app, client):
    register(client)
    login(client)
    _inject_ai(app, [FakeResponse(_payload("unused"))])
    conversation_id = _new_conversation(client)
    for bad in ("", "   ", "\n\t"):
        response = client.post(
            f"/career-guidance/conversations/{conversation_id}/messages",
            json={"content": bad},
        )
        assert response.status_code == 400
        assert response.get_json()["error"]["code"] == "empty_message"


def test_nvidia_response_is_handled_correctly(app, client):
    register(client)
    login(client)
    reply = "## Suggested path\n- Use your Python skills\n- Learn system design"
    _inject_ai(app, [FakeResponse(_payload(reply))])
    conversation_id = _new_conversation(client)
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"message": "What should I learn next?"},
    )
    assert response.status_code == 200
    assert response.get_json()["assistant_message"]["content"] == reply


def test_provider_failure_produces_controlled_error(app, client):
    register(client)
    login(client)
    _inject_ai(app, [AIConnectionError("upstream unavailable")])
    conversation_id = _new_conversation(client)
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "Help me prepare for interviews"},
    )
    assert response.status_code == 503
    body = response.get_json()
    assert body["ok"] is False
    assert body["error"]["code"] == "ai_unavailable"
    assert "upstream" not in body["error"]["message"].lower()
    # The user's message is retained; no fabricated assistant reply is stored.
    detail = client.get(f"/career-guidance/conversations/{conversation_id}").get_json()
    assert [m["role"] for m in detail["conversation"]["messages"]] == ["user"]


# ---- 7-8, 11. Context isolation -------------------------------------------
def test_resume_context_retrieved_for_correct_user(app):
    with app.app_context():
        alice = _create_user("alice@example.com", ["Python", "Flask"])
        bob = _create_user("bob@example.com", ["Kubernetes"])
        db.session.add(Resume(user_id=alice.id, filename="a.pdf", stored_filename="a.pdf",
                              status="parsed", raw_text="alice private resume text", checksum="a"))
        db.session.add(Resume(user_id=bob.id, filename="b.pdf", stored_filename="b.pdf",
                              status="parsed", raw_text="bob private resume text", checksum="b"))
        db.session.commit()
        alice_context = build_chat_context(alice.id)
        bob_context = build_chat_context(bob.id)
        assert "Python" in alice_context["skills"]
        assert "Kubernetes" not in alice_context["skills"]
        assert "alice private resume text" not in str(bob_context)
        assert "Kubernetes" in bob_context["skills"]
        assert "Python" not in bob_context["skills"]


def test_missing_resume_is_handled_gracefully(app, client):
    with app.app_context():
        user = User(email="noresume@example.com")
        user.set_password("secret123")
        db.session.add(user)
        db.session.flush()
        db.session.add(CandidateProfile(user_id=user.id, skills=["Communication"]))
        db.session.commit()
    with app.app_context():
        user_id = User.query.filter_by(email="noresume@example.com").first().id
        context = build_chat_context(user_id)
    assert context["resume_uploaded"] is False
    login(client, email="noresume@example.com", password="secret123")
    assert context["skills"] != ""

    _inject_ai(app, [FakeResponse(_payload("General guidance works."))])
    conversation_id = _new_conversation(client)
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "Can you still help without a resume?"},
    )
    assert response.status_code == 200


def test_another_users_resume_cannot_be_accessed(app):
    with app.app_context():
        alice = _create_user("ctx-a@example.com", ["TensorFlow"])
        bob = _create_user("ctx-b@example.com", ["Salesforce"])
        db.session.commit()
        context = build_chat_context(bob.id)
        assert "TensorFlow" not in str(context)
        assert "Salesforce" in str(context)


# ---- 9-10, 12. Conversation continuity and ownership ----------------------
def test_follow_up_messages_retain_conversation_context(app, client):
    register(client)
    login(client)
    provider = _inject_ai(app, [
        FakeResponse(_payload("First reply.")),
        FakeResponse(_payload("Follow-up reply.")),
    ])
    conversation_id = _new_conversation(client)
    client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "Create a learning roadmap for Python"},
    )
    client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "What about projects?"},
    )
    assert len(provider._opener.requests) == 2
    second_body = json.loads(provider._opener.requests[1][0].data.decode("utf-8"))
    second_text = json.dumps(second_body)
    assert "Create a learning roadmap for Python" in second_text
    assert "What about projects?" in second_text
    detail = client.get(f"/career-guidance/conversations/{conversation_id}").get_json()
    assert len(detail["conversation"]["messages"]) == 4


def test_conversation_ownership_is_enforced_on_every_operation(app, client):
    with app.app_context():
        owner = User(email="owner@example.com")
        owner.set_password("secret123")
        db.session.add(owner)
        db.session.flush()
        conversation = CareerConversation(user_id=owner.id, title="Private chat")
        db.session.add(conversation)
        db.session.flush()
        db.session.add(CareerMessage(conversation_id=conversation.id, role="user",
                                     content="private message"))
        db.session.commit()
        conversation_id = conversation.id

    register(client, email="intruder@example.com")
    login(client, email="intruder@example.com")
    _inject_ai(app, [FakeResponse(_payload("should not be used"))])

    assert client.get(f"/career-guidance/conversations/{conversation_id}").status_code == 404
    assert client.delete(f"/career-guidance/conversations/{conversation_id}").status_code == 404
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "let me in"},
    )
    assert response.status_code == 404
    with app.app_context():
        assert CareerMessage.query.filter_by(conversation_id=conversation_id).count() == 1


def test_another_users_conversation_cannot_be_accessed_by_id(app, client):
    with app.app_context():
        owner = User(email="owner2@example.com")
        owner.set_password("secret123")
        db.session.add(owner)
        db.session.flush()
        conversation = CareerConversation(user_id=owner.id, title="Other user chat")
        db.session.add(conversation)
        db.session.commit()
        conversation_id = conversation.id
    register(client, email="viewer@example.com")
    login(client, email="viewer@example.com")
    assert client.get(f"/career-guidance/?c={conversation_id}").status_code == 200
    assert b"Other user chat" not in client.get("/career-guidance/").data


# ---- 13-16. Regression checks ---------------------------------------------
def test_existing_application_routes_remain_functional(client):
    register(client)
    login(client)
    for path in ("/dashboard/", "/resume/", "/jd/", "/profile/"):
        assert client.get(path).status_code == 200, path


def test_existing_interview_generation_remains_functional(client):
    register(client)
    login(client)
    assert client.get("/interview/setup").status_code == 200


def test_existing_answer_evaluation_remains_functional():
    result = evaluate_answer("Encapsulation and reusability are core OOP advantages.",
                             ["encapsulation", "reusability"])
    assert result["evaluator_version"] == "baseline_v1"
    assert result["overall"] > 0


def test_existing_rag_helper_remains_functional():
    assert distance_to_similarity(0.2, metric="cosine") == 0.8


# ---- New: validation, persistence, history, context --------------------------
def test_invalid_ai_response_produces_controlled_error(app, client):
    register(client)
    login(client)
    _inject_ai(app, [AIInvalidResponseError("bad payload from provider")])
    conversation_id = _new_conversation(client)
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "hello"},
    )
    assert response.status_code == 503
    body = response.get_json()
    assert body["ok"] is False
    assert body["error"]["code"] == "ai_unavailable"
    # Nothing fabricated: only the user message is kept.
    detail = client.get(f"/career-guidance/conversations/{conversation_id}").get_json()
    assert [m["role"] for m in detail["conversation"]["messages"]] == ["user"]


def test_message_length_is_validated(app, client):
    register(client)
    login(client)
    _inject_ai(app, [FakeResponse(_payload("unused"))])
    conversation_id = _new_conversation(client)
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "x" * 4001},
    )
    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "message_too_long"
    # The limit itself is accepted.
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "x" * 4000},
    )
    assert response.status_code == 200


def test_invalid_message_payload_shapes_are_rejected(app, client):
    register(client)
    login(client)
    conversation_id = _new_conversation(client)
    # JSON array body instead of an object.
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        data="[1, 2, 3]",
        content_type="application/json",
    )
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_message"
    # Missing content key entirely.
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={},
    )
    assert response.status_code == 400


def test_api_response_shapes_are_stable(app, client):
    register(client)
    login(client)
    _inject_ai(app, [FakeResponse(_payload("Shape test reply."))])

    response = client.post("/career-guidance/conversations", json={})
    assert response.status_code == 201
    conversation = response.get_json()["conversation"]
    assert set(conversation) == {"id", "title", "created_at", "updated_at"}

    response = client.post(
        f"/career-guidance/conversations/{conversation['id']}/messages",
        json={"content": "shape check"},
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["ok"] is True
    for key in ("conversation", "user_message", "assistant_message", "intent"):
        assert key in body
    assert set(body["user_message"]) == {"id", "role", "content", "created_at"}
    assert body["user_message"]["role"] == "user"
    assert set(body["assistant_message"]) == {"id", "role", "content", "created_at"}
    assert body["assistant_message"]["role"] == "assistant"

    listing = client.get("/career-guidance/conversations").get_json()
    assert listing["ok"] is True
    assert any(c["id"] == conversation["id"] for c in listing["conversations"])

    detail = client.get(f"/career-guidance/conversations/{conversation['id']}").get_json()
    assert detail["ok"] is True
    assert len(detail["conversation"]["messages"]) == 2


def test_assistant_response_is_persisted(app, client):
    register(client)
    login(client)
    _inject_ai(app, [FakeResponse(_payload("Persisted reply."))])
    conversation_id = _new_conversation(client)
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "Say something useful"},
    )
    assert response.status_code == 200
    detail = client.get(f"/career-guidance/conversations/{conversation_id}").get_json()
    messages = detail["conversation"]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "Say something useful"
    assert messages[1]["content"] == "Persisted reply."
    assert messages[0]["id"] < messages[1]["id"]  # chronological order


def test_conversation_switching_via_api(app, client):
    register(client)
    login(client)
    _inject_ai(app, [
        FakeResponse(_payload("First convo.")),
        FakeResponse(_payload("Second convo.")),
    ])
    id1 = _new_conversation(client)
    id2 = _new_conversation(client)
    assert client.post(
        f"/career-guidance/conversations/{id1}/messages", json={"content": "one"}
    ).status_code == 200
    assert client.post(
        f"/career-guidance/conversations/{id2}/messages", json={"content": "two"}
    ).status_code == 200
    d1 = client.get(f"/career-guidance/conversations/{id1}").get_json()["conversation"]
    d2 = client.get(f"/career-guidance/conversations/{id2}").get_json()["conversation"]
    assert [m["content"] for m in d1["messages"]] == ["one", "First convo."]
    assert [m["content"] for m in d2["messages"]] == ["two", "Second convo."]
    page = client.get(f"/career-guidance/?c={id2}").data
    assert b"Second convo." in page


def test_conversation_deletion(app, client):
    register(client)
    login(client)
    _inject_ai(app, [FakeResponse(_payload("bye"))])
    conversation_id = _new_conversation(client)
    assert client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "hello"},
    ).status_code == 200
    response = client.delete(f"/career-guidance/conversations/{conversation_id}")
    assert response.status_code == 200
    assert response.get_json()["ok"] is True
    assert client.get(f"/career-guidance/conversations/{conversation_id}").status_code == 404
    listing = client.get("/career-guidance/conversations").get_json()
    assert all(c["id"] != conversation_id for c in listing["conversations"])


def test_missing_profile_and_resume_is_handled(app, client):
    with app.app_context():
        user = User(email="noprofile@example.com")
        user.set_password("secret123")
        db.session.add(user)
        db.session.commit()
        user_id = user.id
        context = build_chat_context(user_id)
    assert context["resume_uploaded"] is False
    assert context["profile_data_present"] is False
    assert context["skills"] == "(not provided)"

    login(client, email="noprofile@example.com")
    provider = _inject_ai(app, [FakeResponse(_payload("General guidance."))])
    conversation_id = _new_conversation(client)
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "Can you still help without a resume?"},
    )
    assert response.status_code == 200
    assert response.get_json()["assistant_message"]["content"] == "General guidance."
    # The prompt must not invent profile facts for a user without one.
    system_text = json.loads(
        provider._opener.requests[0][0].data.decode("utf-8")
    )["messages"][0]["content"]
    assert "resume uploaded: no" in system_text
    assert "profile data present: no" in system_text


def test_candidate_context_is_passed_to_llm(app, client):
    with app.app_context():
        user = _create_user("ctx-llm@example.com", ["Python", "Flask", "Docker"])
        db.session.commit()
    login(client, email="ctx-llm@example.com")
    provider = _inject_ai(app, [FakeResponse(_payload("Context ok."))])
    conversation_id = _new_conversation(client)
    response = client.post(
        f"/career-guidance/conversations/{conversation_id}/messages",
        json={"content": "Help me with my career path"},
    )
    assert response.status_code == 200
    payload = json.loads(provider._opener.requests[0][0].data.decode("utf-8"))
    assert payload["messages"][0]["role"] == "system"
    system_text = payload["messages"][0]["content"]
    assert "CANDIDATE PROFILE" in system_text
    for fact in ("Python", "Flask", "Docker", "Backend Developer"):
        assert fact in system_text
    assert "Help me with my career path" in payload["messages"][-1]["content"]
    # Persisted messages are visible afterwards.
    detail = client.get(f"/career-guidance/conversations/{conversation_id}").get_json()
    assert len(detail["conversation"]["messages"]) == 2
