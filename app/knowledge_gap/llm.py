"""Small LLM helper shared by the Knowledge Gap Detector services.

Uses the existing NVIDIA-backed ``AIService`` and prompt registry. Every call
is best-effort: when the provider is unavailable or returns invalid JSON the
caller receives ``None`` and falls back to its deterministic implementation.
No second LLM provider is introduced.
"""
from __future__ import annotations

import logging

from app.ai.client import extract_json

logger = logging.getLogger(__name__)


def get_ai_service(app):
    from app.ai.client import get_ai_service as _get

    try:
        return _get(app)
    except Exception:  # noqa: BLE001
        return None


def ai_configured(ai_service) -> bool:
    return bool(ai_service is not None and getattr(ai_service, "configured", False))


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
