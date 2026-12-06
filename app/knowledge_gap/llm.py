"""Small LLM helper shared by the Knowledge Gap Detector services.

Uses the existing NVIDIA-backed ``AIService`` and prompt registry. Every call
is best-effort: when the provider is unavailable or returns invalid JSON the
caller receives ``None`` and falls back to its deterministic implementation.
No second LLM provider is introduced.

:class:`GapAI` wraps one analysis run with a shared time budget and a
fail-fast circuit breaker, so a slow or unreachable provider can never keep
the candidate waiting for minutes across several sequential calls.
"""
from __future__ import annotations

import logging
import time
from threading import Lock

from app.ai.client import extract_json
from app.ai.exceptions import AIConfigurationError, AITimeoutError

logger = logging.getLogger(__name__)


def get_ai_service(app):
    from app.ai.client import get_ai_service as _get

    try:
        return _get(app)
    except Exception:  # noqa: BLE001
        return None


def ai_configured(ai_service) -> bool:
    return bool(ai_service is not None and getattr(ai_service, "configured", False))


class GapAI:
    """Budgeted, fail-fast wrapper around ``AIService`` for one analysis run.

    Every gap-detector LLM call shares one deadline. Once the budget is spent
    (or the first call fails/times out) the wrapper disables itself and all
    remaining services fall back to their deterministic implementations.
    ``configured`` therefore stays truthful for ``ai_configured``.
    """

    def __init__(self, service, *, budget_seconds: float = 45.0, call_timeout: float = 15.0):
        self.service = service
        self.budget_seconds = float(budget_seconds)
        self.call_timeout = float(call_timeout)
        self.deadline = time.monotonic() + self.budget_seconds
        self._lock = Lock()
        self._disabled = False
        self.calls = 0

    @property
    def configured(self) -> bool:
        return (
            not self._disabled
            and self.service is not None
            and bool(getattr(self.service, "configured", False))
        )

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def disable(self) -> None:
        self._disabled = True

    def complete(self, prompt: str, **kwargs):
        if not self.configured:
            raise AIConfigurationError("AI refinement is unavailable for this analysis run.")
        remaining = self.remaining()
        if remaining <= 1.0:
            self.disable()
            raise AITimeoutError("The AI refinement time budget for this analysis is exhausted.")
        timeout = min(self.call_timeout, remaining)
        kwargs["timeout"] = timeout
        with self._lock:
            self.calls += 1
        try:
            return self.service.complete(prompt, **kwargs)
        except Exception:
            # One failure disables the rest of the run: no repeated waits.
            self.disable()
            raise


def make_gap_ai(app, ai_service=None) -> GapAI | None:
    """Return a budgeted wrapper, or ``None`` when AI refinement is off.

    ``None`` makes every caller use its deterministic implementation.
    """
    if app is not None and not app.config.get("KNOWLEDGE_GAP_AI_REFINEMENT", True):
        return None
    service = ai_service if ai_service is not None else get_ai_service(app)
    if not ai_configured(service):
        return None
    budget = float((app.config.get("KNOWLEDGE_GAP_AI_BUDGET_SECONDS", 45) if app is not None else 45) or 45)
    call_timeout = float((app.config.get("KNOWLEDGE_GAP_AI_CALL_TIMEOUT", 15) if app is not None else 15) or 15)
    return GapAI(service, budget_seconds=budget, call_timeout=call_timeout)


def llm_json(ai_service, prompt_name: str, context: dict, *, temperature: float = 0.1,
             max_tokens: int = 1800):
    """Render *prompt_name* and return the parsed JSON object (or ``None``)."""
    if not ai_configured(ai_service):
        return None
    try:
        result = ai_service.complete(
            "",
            prompt_name=prompt_name,
            prompt_context=context,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            use_fallback=False,
        )
    except Exception as e:  # noqa: BLE001 - deterministic fallback handles it
        logger.warning("Knowledge gap LLM call failed (%s): %s", prompt_name, e)
        return None
    parsed = (getattr(result, "raw", None) or {}).get("parsed")
    if parsed is None:
        parsed = extract_json(getattr(result, "content", "") or "")
    if isinstance(parsed, list):
        parsed = next((x for x in parsed if isinstance(x, dict)), None)
    if not isinstance(parsed, dict):
        logger.warning("Knowledge gap LLM returned no usable JSON (%s); using deterministic fallback", prompt_name)
        return None
    return parsed
