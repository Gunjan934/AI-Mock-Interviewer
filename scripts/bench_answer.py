"""Benchmark POST /interview/<id>/answer end-to-end with a fake slow AI provider.

Measures wall time + number of AI calls. Provider latency is configurable so
results are reproducible; this measures OUR overhead + call count, not the
external NVIDIA provider speed (which is out of our control).
"""
import sys
import time

sys.path.insert(0, "E:/Interv_project")

from app import create_app
from app.config import Config
from app.extensions import db


class BenchConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    NVIDIA_API_KEY = "x"
    NVIDIA_CHAT_MODEL = "fake"
    AI_ANSWER_EVALUATION = True
    RAG_ENABLED = False
    ML_ANSWER_EVALUATION_ENABLED = False


class FakeProvider:
    name = "nvidia"
    configured = True

    def __init__(self, latency=0.25):
        self.latency = latency
        self.model = "fake"
        self.calls = []

    def chat(self, messages, *, temperature=0.7, max_tokens=None, json_mode=False, timeout=None):
        self.calls.append({"json_mode": json_mode, "max_tokens": max_tokens})
        time.sleep(self.latency)
        from app.ai.providers.base import ChatResult

        # Return a minimal valid payload. We try to satisfy evaluator + agent + question shapes.
        content = _payload_for(messages)
        return ChatResult(content=content, model="fake", provider="nvidia", usage=None, raw={})


def _payload_for(messages):
    import json

    text = " ".join(m.content for m in messages).lower()
    if "evaluator" in text or "evaluation" in text or "candidate answer" in text and "score" in text:
        return json.dumps({
            "overall_assessment": "ok",
            "scores": {k: {"score": 3, "reason": "r"} for k in
                       ["correctness", "relevance", "completeness", "clarity", "practical_understanding"]},
            "strengths": ["s"], "improvements": ["i"],
        })
    if "action" in text and ("follow_up" in text or "next_question" in text):
        return json.dumps({"action": "NEXT_QUESTION", "reason": "r", "question": "q?"})
    # question generation
    return json.dumps({
        "question": "A generated question?", "category": "technical", "difficulty": "standard",
        "skill": "x", "expected_concepts": ["a"], "reason": "r", "question_type": "applied",
        "evaluation_focus": "e",
    })


def main():
    latency = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
    mode = sys.argv[2] if len(sys.argv) > 2 else "ai"
    app = create_app(BenchConfig)
    provider = FakeProvider(latency=latency)
    with app.app_context():
        db.create_all()
        from app.models.interview import InterviewSession, SessionQuestion, STATUS_ACTIVE
        from app.models.user import User

        u = User(email="b@example.com", password_hash="x")
        db.session.add(u)
        db.session.flush()
        s = InterviewSession(
            user_id=u.id, role="Software Engineer", category="technical",
            difficulty="standard", num_questions=5, status=STATUS_ACTIVE,
            ai_mode=(mode == "ai"), ai_interview_type="general" if mode == "ai" else None,
        )
        db.session.add(s)
        db.session.flush()
        t = SessionQuestion(session_id=s.id, sequence=0, question_text="What is a database index?",
                            keywords=["index", "btree"], source="ai_generated" if mode == "ai" else "bank")
        db.session.add(t)
        db.session.commit()
        sid = s.id
        tid = t.id
        uid = u.id

    # inject fake provider
    app.extensions["ai_service"].provider = provider

    client = app.test_client()
    with client.session_transaction() as sess:
        sess["_user_id"] = str(uid)
        sess["_fresh"] = True

    answer = ("A database index is an auxiliary data structure that speeds up lookups. "
              "A B-tree keeps keys ordered so range scans are efficient. It trades extra "
              "storage and slower writes for faster reads, and I would add one on columns "
              "frequently used in WHERE clauses after checking query plans.")

    t0 = time.perf_counter()
    resp = client.post(f"/interview/{sid}/answer", data={
        "turn_id": tid, "answer_text": answer, "csrf_token": "x",
    }, follow_redirects=False)
    dt = time.perf_counter() - t0
    n = len(provider.calls)
    print(f"mode={mode} latency={latency}s status={resp.status_code} "
          f"wall={dt:.3f}s ai_calls={n}")
    return dt, n


if __name__ == "__main__":
    main()
