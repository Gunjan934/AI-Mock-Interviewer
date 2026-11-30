"""Adaptive follow-up support (Phase 2 — implemented).

Historically a FUTURE_SCOPE placeholder. The live implementation now
lives in :mod:`app.ai.services.agent` (agent decision) and
:mod:`app.ai.services.question_gen` (question generation); this module
keeps the historical import path working for later phases.
"""
from app.ai.services import agent  # noqa: F401
from app.ai.services.agent import (  # noqa: F401
    ACTION_CLARIFY,
    ACTION_FINISH,
    ACTION_FOLLOW_UP,
    ACTION_NEXT,
    VALID_ACTIONS,
    decide,
    validate_decision,
)
from app.ai.services.question_gen import (  # noqa: F401
    generate_questions,
    validate_questions,
)
