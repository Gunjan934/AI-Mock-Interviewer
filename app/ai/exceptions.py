"""Structured exceptions for AI providers.

Every provider failure is normalised into one of these types so that
services, routes and templates can react without parsing raw HTTP errors.
Exception messages never contain API keys, request headers or prompt
contents — only safe context (provider, model, status code).
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def redact(text: str, secrets: list[str]) -> str:
    """Remove secret substrings from *text* before logging or display."""
    out = text or ""
    for secret in secrets:
        if secret and secret in out:
            out = out.replace(secret, "***")
    return out


class AIProviderError(Exception):
    """Base class for all AI provider failures."""

    code = "provider_error"
    retryable = False  # overridden by subclasses where retry makes sense

    def __init__(self, message: str, *, status_code: int | None = None,
                 model: str | None = None, provider: str = "nvidia"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.model = model
        self.provider = provider

    def safe_dict(self) -> dict:
        """JSON-safe representation (never includes secrets)."""
        return {
            "code": self.code,
            "provider": self.provider,
            "model": self.model,
            "status_code": self.status_code,
            "retryable": self.retryable,
            "message": self.message,
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"{type(self).__name__}(code={self.code!r}, "
            f"status={self.status_code!r}, msg={self.message!r})"
        )


class AIConfigurationError(AIProviderError):
    """Provider is not configured (missing API key or model)."""

    code = "not_configured"
    retryable = False


class AIAuthenticationError(AIProviderError):
    """Invalid, expired or revoked API credentials (HTTP 401/403)."""

    code = "authentication_failed"
    retryable = False


class AIRateLimitError(AIProviderError):
    """Rate limit or quota exceeded (HTTP 429)."""

    code = "rate_limited"
    retryable = True


class AITimeoutError(AIProviderError):
    """Request timed out."""

    code = "timeout"
    retryable = True


class AIConnectionError(AIProviderError):
    """Network-level failure (DNS, connection refused, TLS, etc.)."""

    code = "connection_failed"
    retryable = True


class AIInvalidResponseError(AIProviderError):
    """Response payload was not valid JSON or missed expected fields."""

    code = "invalid_response"
    retryable = False


class AIValidationError(AIProviderError):
    """Parsed output failed structured-output validation."""

    code = "validation_failed"
    retryable = False
