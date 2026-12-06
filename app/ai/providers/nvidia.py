"""NVIDIA NIM provider (Phase 1 — live implementation).

Talks to the NVIDIA-hosted, OpenAI-compatible NIM endpoint, e.g.::

    POST https://integrate.api.nvidia.com/v1/chat/completions
    Authorization: Bearer <NVIDIA_API_KEY>

The default model ``meta/llama-3.1-8b-instruct`` is the documented
quick-start model on build.nvidia.com but is **used only when configured**
via ``NVIDIA_CHAT_MODEL`` (or injected explicitly) — the provider never
assumes a model silently.

All network, retry, timeout and parsing behaviour lives here so that the
AI service layer and Flask routes stay free of HTTP details.  Failures are
raised as typed :mod:`app.ai.exceptions` errors and never include the API
key in messages or logs.
"""
from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request

from app.ai.exceptions import (
    AIConnectionError,
    AIInvalidResponseError,
    AIRateLimitError,
    AITimeoutError,
    AIProviderError,
    AIAuthenticationError,
    AIConfigurationError,
    redact,
)
from app.ai.providers.base import BaseAIProvider, ChatMessage, ChatResult

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
# Documented NVIDIA quick-start model (build.nvidia.com). Only used when
# explicitly configured; see .env.example.
DOCUMENTED_DEFAULT_MODEL = "meta/llama-3.1-8b-instruct"

_RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}


def _status_to_error(status: int, body_snippet: str, *, model: str | None) -> AIProviderError:
    msg = f"NVIDIA NIM request failed (HTTP {status})."
    if status in (401, 403):
        return AIAuthenticationError(msg + " Check NVIDIA_API_KEY.", status_code=status, model=model)
    if status == 429:
        return AIRateLimitError(msg + " Rate limit or quota exceeded; retry shortly.", status_code=status, model=model)
    if status in (408, 504):
        return AITimeoutError(msg, status_code=status, model=model)
    if status == 400:
        return AIInvalidResponseError(msg + " The request was rejected by the API.", status_code=status, model=model)
    err = AIProviderError(msg, status_code=status, model=model)
    if status in _RETRYABLE_CODES:
        err.retryable = True
    return err


class NvidiaProvider(BaseAIProvider):
    """Live NVIDIA NIM chat provider (OpenAI-compatible)."""

    name = "nvidia"

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        *,
        timeout: float = 60.0,
        max_retries: int = 2,
        retry_backoff: float = 1.0,
        opener=None,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.model = (model or "").strip()
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff = max(0.0, float(retry_backoff))
        # opener is injectable for tests; defaults to urllib's global opener.
        self._opener = opener

    # -- configuration ----------------------------------------------------

    @property
    def configured(self) -> bool:
        """True when a key and model are both available."""
        return bool(self.api_key and self.model)

    def require_configured(self) -> None:
        missing = []
        if not self.api_key:
            missing.append("NVIDIA_API_KEY")
        if not self.model:
            missing.append("NVIDIA_CHAT_MODEL")
        if missing:
            raise AIConfigurationError(
                "NVIDIA NIM is not configured. Set " + ", ".join(missing) + " in your .env file."
            )

    def safe_dict(self) -> dict:
        """Credential-free snapshot of the provider configuration."""
        return {
            "provider": "nvidia",
            "configured": self.configured,
            "base_url": self.base_url,
            "model": self.model or None,
            "has_api_key": bool(self.api_key),
        }

    def health(self) -> dict:
        """Credential-free status snapshot (no network call)."""
        snapshot = self.safe_dict()
        snapshot["status"] = "ready" if self.configured else "not_configured"
        return snapshot

    # -- chat completions ---------------------------------------------------

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        json_mode: bool = False,
        timeout: float | None = None,
    ) -> ChatResult:
        self.require_configured()
        if not messages:
            raise AIInvalidResponseError("At least one chat message is required.", model=self.model)

        payload: dict = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": float(temperature),
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        body = json.dumps(payload).encode("utf-8")
        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        effective_timeout = self.timeout if timeout is None else float(timeout)
        last_error: AIProviderError | None = None

        for attempt in range(1, self.max_retries + 1):
            request = urllib.request.Request(
                endpoint, data=body, method="POST", headers=headers,
            )
            logger.info(
                "nvidia chat attempt=%s model=%s messages=%s json_mode=%s",
                attempt, self.model, len(messages), json_mode,
            )
            try:
                # TOTAL per-attempt deadline. urllib's `timeout` is per socket
                # operation; a server can trickle bytes and exceed it. We run
                # the blocking open+read in a daemon worker and enforce an
                # overall wall-clock budget, raising AITimeoutError so callers
                # fall back gracefully instead of hanging for minutes.
                raw_bytes, status = self._open_total(
                    request, effective_timeout, self._opener,
                )
            except urllib.error.HTTPError as exc:  # HTTP error status
                snippet = ""
                try:
                    snippet = exc.read().decode("utf-8", "replace")[:500]
                except Exception:  # pragma: no cover - unreadable body
                    snippet = ""
                err = _status_to_error(exc.code, snippet, model=self.model)
                err.message = redact(err.message, [self.api_key])
                logger.warning("nvidia HTTP error status=%s attempt=%s", exc.code, attempt)
                last_error = err
                if err.retryable and attempt < self.max_retries:
                    self._sleep(attempt, exc)
                    continue
                raise err from None
            except urllib.error.URLError as exc:
                reason = getattr(exc, "reason", exc)
                if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
                    err = AITimeoutError("NVIDIA NIM request timed out.", model=self.model)
                else:
                    err = AIConnectionError(
                        f"NVIDIA NIM connection failed: {redact(str(reason), [self.api_key])}",
                        model=self.model,
                    )
                logger.warning("nvidia connection error attempt=%s", attempt)
                last_error = err
                if attempt < self.max_retries:
                    self._sleep(attempt, err)
                    continue
                raise err from None
            except (TimeoutError, ConnectionError, OSError) as exc:
                if isinstance(exc, TimeoutError):
                    err = AITimeoutError("NVIDIA NIM request timed out.", model=self.model)
                else:
                    err = AIConnectionError(
                        f"NVIDIA NIM connection failed: {redact(str(exc), [self.api_key])}",
                        model=self.model,
                    )
                logger.warning("nvidia network error attempt=%s", attempt)
                last_error = err
                if attempt < self.max_retries:
                    self._sleep(attempt, err)
                    continue
                raise err from None

            # Successful HTTP response — parse strictly.
            if status < 200 or status >= 300:
                err = _status_to_error(status, "", model=self.model)
                last_error = err
                if err.retryable and attempt < self.max_retries:
                    self._sleep(attempt, err)
                    continue
                raise err
            return self._parse_response(raw_bytes)

        # Defensive: loop always raises on final attempt, but keep a fallback.
        assert last_error is not None
        raise last_error

    def _parse_response(self, raw_bytes: bytes) -> ChatResult:
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise AIInvalidResponseError(
                "NVIDIA NIM returned a non-JSON response.", model=self.model,
            ) from exc
        if not isinstance(data, dict):
            raise AIInvalidResponseError("NVIDIA NIM returned an unexpected payload shape.", model=self.model)
        choices = data.get("choices")
        if not choices or not isinstance(choices, list):
            raise AIInvalidResponseError(
                "NVIDIA NIM response missing 'choices'.", model=self.model,
            )
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if content is None or not isinstance(content, str) or not content.strip():
            raise AIInvalidResponseError(
                "NVIDIA NIM response missing message content.", model=self.model,
            )
        return ChatResult(
            content=content.strip(),
            model=data.get("model") or self.model,
            provider="nvidia",
            usage=data.get("usage") if isinstance(data.get("usage"), dict) else None,
            raw=data,
        )

    @staticmethod
    def _open_total(request, effective_timeout: float, opener):
        """open + read with a TOTAL wall-clock budget; re-raises originals.

        Returns ``(raw_bytes, status)``. Raises ``TimeoutError`` if the whole
        attempt exceeds ``effective_timeout``; propagates urllib/socket errors
        unchanged so existing handlers convert them. The blocking call runs in
        a daemon thread which cannot be killed; we simply stop waiting.
        """
        def _do():
            if opener is not None:
                response = opener.open(request, timeout=effective_timeout)
            else:
                response = urllib.request.urlopen(request, timeout=effective_timeout)
            with response:
                raw = response.read()
                status = getattr(response, "status", 200)
            return raw, status

        # Total budget: socket timeout + margin; never trust per-op timeout alone.
        total = max(1.0, float(effective_timeout)) + 1.0
        import threading

        box: dict = {}

        def _runner():
            try:
                box["value"] = _do()
            except BaseException as exc:  # noqa: BLE001 - re-raised in caller
                box["error"] = exc

        th = threading.Thread(target=_runner, daemon=True)
        th.start()
        th.join(timeout=total)
        if th.is_alive():
            # Stop waiting; daemon thread cannot block us or process exit.
            raise TimeoutError("NVIDIA NIM total request timed out.")
        if "error" in box:
            raise box["error"]
        return box.get("value", (b"", 200))

    def _sleep(self, attempt: int, error: AIProviderError | None) -> None:
        delay = self.retry_backoff * attempt
        if isinstance(error, AIRateLimitError):
            delay = max(delay, 2.0)
        if delay > 0:
            time.sleep(delay)
