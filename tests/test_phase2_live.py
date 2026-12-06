"""Live Phase 2 verification — ONLY runs when real credentials are set.

Never prints the API key. Skips when unconfigured.
Set NVIDIA_API_KEY + NVIDIA_CHAT_MODEL in .env, then:
    python -m pytest tests/test_phase2_live.py -q -s
"""
import os

import pytest

from app.ai.client import AIService
from app.ai.providers.nvidia import NvidiaProvider
from app.ai.services.agent import decide
from app.ai.services.question_gen import generate_questions

pytestmark = pytest.mark.skipif(
    not (os.environ.get("NVIDIA_API_KEY") and os.environ.get("NVIDIA_CHAT_MODEL")),
    reason="NVIDIA_API_KEY / NVIDIA_CHAT_MODEL not configured — live test pending credentials",
)


def _service():
    return AIService(provider=NvidiaProvider(
        api_key=os.environ["NVIDIA_API_KEY"],
        base_url=os.environ.get("NVIDIA_API_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        model=os.environ["NVIDIA_CHAT_MODEL"],
        timeout=60, max_retries=1,
    ))


def test_live_question_generation():
    context = {"role": "Python Developer", "category": "technical",
               "difficulty": "standard", "skills": "Python, Flask",
               "experience": "2 years experience",
               "resume_summary": "skills: Python, Flask",
               "jd_requirements": "REST APIs", "asked_questions": []}
    questions, model = generate_questions(
        _service(), context, count=2,
        category="technical", difficulty="standard")
    assert len(questions) >= 1
    assert all(q["question"] for q in questions)


def test_live_agent_decision():
    decision = decide(
        _service(), category="technical", role="Python Developer",
        difficulty="standard", current_question="What is normalization in DBMS?",
        candidate_answer="It removes redundancy.",
        asked_questions=["What is normalization in DBMS?"],
        follow_ups_used=0, follow_up_limit=2, main_answered=1,
        questions_remaining=1)
    assert decision["action"] in ("FOLLOW_UP", "CLARIFY", "NEXT_QUESTION", "FINISH")
