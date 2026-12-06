"""Application-level AI service (Phase 1).

``AIService`` is the only entry point application code (services, routes)
should use to talk to an LLM.  It:

* resolves configuration from the Flask app config / environment,
* builds a :class:`NvidiaProvider` lazily (safe when unconfigured),
* validates structured (JSON) outputs against a small schema DSL,
* falls back to a safe deterministic response when the provider is
  unavailable, and
* never raises provider internals to the UI — callers get typed errors
  (see :mod:`app.ai.exceptions`) or fallback results.
"""
from __future__ import annotations

import json
import logging
import os
import time

from app.ai.exceptions import (
    AIProviderError,
    AIValidationError,
    redact,
)
from app.ai.prompts import build_prompt
from app.ai.providers.base import ChatMessage, ChatResult
from app.ai.providers.nvidia import DEFAULT_BASE_URL, NvidiaProvider

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Structured-output validation (small, dependency-free schema DSL)
# ----------------------------------------------------------------------
def validate_structured(value, schema: dict) -> None:
    """Validate *value* against *schema*; raise :class:`AIValidationError`.

    Supported schema keys (all optional):
      ``type``    one of ``object`` / ``array`` / ``string`` / ``number`` / ``boolean``
      ``required``  list of required keys (objects only)
      ``keys``     dict of key -> sub-schema (objects only)
      ``items``    sub-schema for arrays
    """
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            raise AIValidationError("Expected a JSON object from the model.")
        for key in schema.get("required", []):
            if key not in value:
                raise AIValidationError(f"Missing required key: {key!r}")
        for key, sub in (schema.get("keys") or {}).items():
            if key in value:
                validate_structured(value[key], sub)
    elif expected == "array":
        if not isinstance(value, list):
            raise AIValidationError("Expected a JSON array from the model.")
        for item in value:
            validate_structured(item, schema.get("items") or {})
    elif expected == "string":
        if not isinstance(value, str) or not value.strip():
            raise AIValidationError("Expected a non-empty string field.")
    elif expected == "number":
        if not isinstance(value, (int, float)):
            raise AIValidationError("Expected a numeric field.")
    elif expected == "boolean":
        if not isinstance(value, bool):
            raise AIValidationError("Expected a boolean field.")
    # Absent "type" imposes no constraint.


def _strip_trailing_commas(text: str) -> str:
    """Remove trailing commas before } or ] (common LLM formatting quirk)."""
    import re

    return re.sub(r",(\s*[}\]])", r"\1", text)


def _loads_tolerant(text: str):
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    try:
        return json.loads(_strip_trailing_commas(text))
    except (ValueError, TypeError):
        return None


def extract_json(content: str):
    """Best-effort JSON extraction from model output.

    Handles plain JSON, fenced code blocks and surrounding commentary.
    Tolerates harmless formatting differences (e.g. trailing commas). Returns
    ``None`` when no object/array can be recovered.
    """
    text = (content or "").strip()
    if not text:
        return None
    # Strip markdown fences if present.
    if "```" in text:
        import re

        fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            for block in fenced:
                parsed = _loads_tolerant(block.strip())
                if parsed is not None:
                    return parsed
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    parsed = _loads_tolerant(text)
    if parsed is not None:
        return parsed
    # Search for the outermost {...} or [...] span.
    for start_char, end_char in (("{", "}"), ("[", "]")):
        start = text.find(start_char)
        end = text.rfind(end_char)
        if start != -1 and end > start:
            parsed = _loads_tolerant(text[start:end + 1])
            if parsed is not None:
                return parsed
    return None


class AIService:
    """Application-facing AI service backed by NVIDIA NIM."""

    def __init__(self, provider: NvidiaProvider | None = None, *, fallback_enabled: bool = True):
        self.provider = provider
        self.fallback_enabled = fallback_enabled

    # -- construction from app config --------------------------------------

    @classmethod
    def from_app(cls, app=None, *, config: dict | None = None, fallback_enabled: bool = True):
        """Build a service from a Flask *app* or a plain *config* mapping."""
        if config is not None:
            get = config.get
        elif app is not None:
            get = lambda k, d="": app.config.get(k, d)  # noqa: E731
        else:
            get = lambda k, d="": os.environ.get(k, d)  # noqa: E731
        provider = NvidiaProvider(
            api_key=get("NVIDIA_API_KEY", "") or "",
            base_url=get("NVIDIA_API_BASE_URL", "") or DEFAULT_BASE_URL,
            model=get("NVIDIA_CHAT_MODEL", "") or "",
            timeout=float(get("NVIDIA_TIMEOUT_SECONDS", 60) or 60),
            max_retries=int(get("NVIDIA_MAX_RETRIES", 2) or 2),
            retry_backoff=float(get("NVIDIA_RETRY_BACKOFF_SECONDS", 1.0) or 1.0),
        )
        return cls(provider=provider, fallback_enabled=fallback_enabled)

    # -- status --------------------------------------------------------------

    @property
    def configured(self) -> bool:
        return bool(self.provider and self.provider.configured)

    def health(self) -> dict:
        """Credential-free status snapshot for status pages."""
        if self.provider is None:
            return {"provider": "nvidia", "configured": False, "status": "not_configured"}
        return self.provider.health()

    # -- completion -----------------------------------------------------------

    def complete(
        self,
        prompt: str,
        *,
        system: str = "",
        prompt_name: str | None = None,
        prompt_context: dict | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        json_mode: bool = False,
        schema: dict | None = None,
        use_fallback: bool = True,
        timeout: float | None = None,
    ) -> ChatResult:
        """Send *prompt* and return a :class:`ChatResult`.

        When *prompt_name* is given, the named template is rendered with
        *prompt_context* (prompt wins over the template's user text if
        both are non-empty).  When *json_mode* is set, the response is
        parsed as JSON and validated against *schema* if provided.

        On provider failure, either returns a deterministic fallback
        result (when *use_fallback* and fallback is enabled) or raises
        the typed provider error.
        """
        user_text = prompt
        system_text = system
        if prompt_name is not None:
            context = {"prompt": user_text or prompt}
            context.update(prompt_context or {})
            rendered_system, rendered_user = build_prompt(prompt_name, **context)
            system_text = system_text or rendered_system
            if not user_text:
                user_text = rendered_user

        messages: list[ChatMessage] = []
        if system_text:
            messages.append(ChatMessage(role="system", content=system_text))
        messages.append(ChatMessage(role="user", content=user_text))

        if not self.configured:
            from app.ai.exceptions import AIConfigurationError

            if use_fallback and self.fallback_enabled:
                logger.info("AI fallback: provider not configured")
                return self._fallback(user_text)
            raise AIConfigurationError(
                "The AI service is not configured. Please contact the administrator."
            )

        try:
            result = self.provider.chat(  # type: ignore[union-attr]
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                timeout=timeout,
            )
        except AIProviderError as exc:
            logger.warning("AI provider error code=%s", exc.code)
            if use_fallback and self.fallback_enabled:
                logger.info("AI fallback after provider error code=%s", exc.code)
                return self._fallback(user_text, error=exc)
            raise

        if json_mode:
            parsed = extract_json(result.content)
            if parsed is None:
                err = AIValidationError("Model response was not valid JSON.")
                if use_fallback and self.fallback_enabled:
                    return self._fallback(user_text, error=err)
                raise err
            if schema is not None:
                try:
                    validate_structured(parsed, schema)
                except AIValidationError as err:
                    if use_fallback and self.fallback_enabled:
                        return self._fallback(user_text, error=err)
                    raise
            result = ChatResult(
                content=result.content,
                model=result.model,
                provider=result.provider,
                usage=result.usage,
                raw={"parsed": parsed},
            )
        return result

    def structured(self, prompt: str, *, schema: dict, **kwargs) -> dict:
        """Complete in JSON mode and return the parsed object."""
        result = self.complete(
            prompt,
            json_mode=True,
            schema=schema,
            **kwargs,
        )
        parsed = (result.raw or {}).get("parsed")
        if parsed is None:
            parsed = extract_json(result.content)
        if parsed is None:
            raise AIValidationError("Model response was not valid JSON.")
        return parsed

    # -- playground helper -----------------------------------------------------

    def playground(self, prompt: str, *, use_fallback: bool = False) -> dict:
        """Run the Phase 1 connectivity demonstration prompt.

        Returns a JSON-safe dict with ``ok``/``content``/``model`` or
        ``ok=False`` plus the typed error.  Never raises.
        """
        started = time.monotonic()
        try:
            result = self.complete(
                prompt,
                prompt_name="system.connectivity",
                temperature=0.3,
                max_tokens=256,
                use_fallback=use_fallback,
            )
        except AIProviderError as exc:
            return {
                "ok": False,
                "error": exc.safe_dict(),
                "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
            }
        return {
            "ok": True,
            "content": result.content,
            "model": result.model,
            "provider": result.provider,
            "usage": result.usage,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
        }

    def _fallback(self, user_text: str, *, error: AIProviderError | None = None) -> ChatResult:
        """Deterministic fallback (no LLM content is invented)."""
        detail = error.code if error is not None else "not_configured"
        return ChatResult(
            content=(
                "AI is temporarily unavailable "
                f"({detail}). Please try again later, or continue with "
                "the standard interview flow."
            ),
            model="fallback",
            provider="fallback",
            usage=None,
            raw={"fallback": True, "reason": detail},
        )


def get_ai_service(app=None) -> AIService:
    """Return the app-bound AI service (never caches across test apps)."""
    if app is not None and "ai_service" in app.extensions:
        return app.extensions["ai_service"]
    return AIService.from_app(app)


def register_ai_service(app, *, fallback_enabled: bool = True) -> AIService:
    """Attach an :class:`AIService` to *app* and return it."""
    service = AIService.from_app(app, fallback_enabled=fallback_enabled)
    app.extensions["ai_service"] = service
    return service
