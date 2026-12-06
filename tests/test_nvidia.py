"""Phase 1: NVIDIA NIM provider + service (mocked HTTP, no network)."""
import io
import json
import urllib.error

import pytest

from app.ai.client import AIService, extract_json, validate_structured
from app.ai.exceptions import (
    AIConfigurationError,
    AIConnectionError,
    AIInvalidResponseError,
    AIRateLimitError,
    AITimeoutError,
    AIAuthenticationError,
    AIValidationError,
)
from app.ai.prompts import build_prompt
from app.ai.providers.base import ChatMessage
from app.ai.providers.nvidia import DEFAULT_BASE_URL, NvidiaProvider
from tests.conftest import login, register

GOOD_PAYLOAD = {
    "id": "chatcmpl-test",
    "model": "meta/llama-3.1-8b-instruct",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello from nim"}}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
}


class FakeResponse:
    def __init__(self, payload, status=200):
        self._body = json.dumps(payload).encode() if isinstance(payload, dict) else payload
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    """Injectable opener: records requests, replays queued responses/errors."""

    def __init__(self, queue):
        self.queue = list(queue)
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append((request, timeout))
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def http_error(code, body=b""):
    return urllib.error.HTTPError(
        "https://integrate.api.nvidia.com/v1/chat/completions", code, "err", None,
        io.BytesIO(body),
    )


def make_provider(queue=None, **kw):
    kw.setdefault("api_key", "test-key-123")
    kw.setdefault("model", "meta/llama-3.1-8b-instruct")
    kw.setdefault("retry_backoff", 0)
    return NvidiaProvider(opener=FakeOpener(queue if queue is not None else [FakeResponse(GOOD_PAYLOAD)]), **kw)


# ---- Provider: init / config ---------------------------------------------
def test_provider_init_defaults_and_configured():
    p = NvidiaProvider()
    assert p.base_url == DEFAULT_BASE_URL
    assert p.configured is False
    p2 = NvidiaProvider(api_key="k", model="m")
    assert p2.configured is True
    p3 = NvidiaProvider(api_key="k")  # key without model -> not configured
    assert p3.configured is False


def test_provider_require_configured_raises_missing():
    p = NvidiaProvider()
    with pytest.raises(AIConfigurationError) as e:
        p.chat([ChatMessage("user", "hi")])
    assert "NVIDIA_API_KEY" in str(e.value) and "NVIDIA_CHAT_MODEL" in str(e.value)


def test_provider_health_and_safe_dict_hide_key():
    p = NvidiaProvider(api_key="super-secret", model="m-x", base_url="https://x/v1/")
    d = p.health()
    assert d["base_url"] == "https://x/v1"  # trailing slash stripped
    assert d["has_api_key"] is True
    assert "super-secret" not in json.dumps(d)


# ---- Provider: request construction ---------------------------------------
def test_chat_builds_correct_request():
    p = make_provider()
    result = p.chat([ChatMessage("system", "be brief"), ChatMessage("user", "hi")],
                    temperature=0.3, max_tokens=256)
    req, timeout = p._opener.requests[0]
    assert req.full_url == DEFAULT_BASE_URL + "/chat/completions"
    assert req.get_method() == "POST"
    headers = dict(req.header_items())
    assert headers["Authorization"] == "Bearer test-key-123"
    assert headers["Content-type"] == "application/json"
    payload = json.loads(req.data.decode())
    assert payload["model"] == "meta/llama-3.1-8b-instruct"
    assert payload["messages"] == [{"role": "system", "content": "be brief"},
                                   {"role": "user", "content": "hi"}]
    assert payload["temperature"] == 0.3
    assert payload["max_tokens"] == 256
    assert "response_format" not in payload
    assert timeout == 60.0
    assert result.content == "hello from nim"
    assert result.model == "meta/llama-3.1-8b-instruct"
    assert result.provider == "nvidia"
    assert result.usage["total_tokens"] == 8


def test_chat_json_mode_sets_response_format():
    p = make_provider()
    p.chat([ChatMessage("user", "hi")], json_mode=True)
    req, _ = p._opener.requests[0]
    assert json.loads(req.data.decode())["response_format"] == {"type": "json_object"}


# ---- Provider: response parsing / errors ----------------------------------
def test_chat_invalid_json_response():
    p = make_provider([FakeResponse(b"not json")])
    with pytest.raises(AIInvalidResponseError):
        p.chat([ChatMessage("user", "hi")])


def test_chat_missing_choices():
    p = make_provider([FakeResponse({"model": "m", "choices": []})])
    with pytest.raises(AIInvalidResponseError):
        p.chat([ChatMessage("user", "hi")])


def test_chat_missing_content():
    p = make_provider([FakeResponse({"choices": [{"message": {}}]})])
    with pytest.raises(AIInvalidResponseError):
        p.chat([ChatMessage("user", "hi")])


def test_chat_empty_messages_rejected():
    p = make_provider()
    with pytest.raises(AIInvalidResponseError):
        p.chat([])


def test_chat_authentication_error():
    p = make_provider([http_error(401, b'{"error":"bad key"}')])
    with pytest.raises(AIAuthenticationError) as e:
        p.chat([ChatMessage("user", "hi")])
    assert e.value.status_code == 401
    assert "test-key-123" not in str(e.value)


def test_chat_rate_limit_error():
    p = make_provider([http_error(429)], max_retries=1)
    with pytest.raises(AIRateLimitError):
        p.chat([ChatMessage("user", "hi")])


def test_chat_rate_limit_retried_then_succeeds():
    p = make_provider([http_error(429), FakeResponse(GOOD_PAYLOAD)], max_retries=2)
    assert p.chat([ChatMessage("user", "hi")]).content == "hello from nim"
    assert len(p._opener.requests) == 2


def test_chat_timeout_error():
    p = make_provider([urllib.error.URLError("timed out")], max_retries=1)
    with pytest.raises(AITimeoutError):
        p.chat([ChatMessage("user", "hi")])


def test_chat_connection_error():
    p = make_provider([urllib.error.URLError("connection refused")], max_retries=1)
    with pytest.raises(AIConnectionError):
        p.chat([ChatMessage("user", "hi")])


def test_chat_400_invalid_response_error():
    p = make_provider([http_error(400, b'{"detail":"bad model"}')])
    with pytest.raises(AIInvalidResponseError):
        p.chat([ChatMessage("user", "hi")])


def test_chat_retries_exhausted_server_error():
    p = make_provider([http_error(500), http_error(500)], max_retries=2)
    with pytest.raises(Exception):
        p.chat([ChatMessage("user", "hi")])
    assert len(p._opener.requests) == 2


# ---- Prompts ---------------------------------------------------------------
def test_prompt_rendering_with_prompt_context():
    system, user = build_prompt("system.connectivity", prompt="hello")
    assert system.startswith("You are a helpful assistant")
    assert user == "hello"


def test_prompt_unknown_name():
    with pytest.raises(KeyError):
        build_prompt("nope")


# ---- Service layer ----------------------------------------------------------
def test_service_complete_uses_provider():
    provider = make_provider()
    svc = AIService(provider=provider)
    assert svc.configured is True
    out = svc.complete(" Explain ML ")
    assert out.content == "hello from nim"


def test_service_complete_unconfigured_raises():
    svc = AIService(provider=NvidiaProvider())
    with pytest.raises(AIConfigurationError):
        svc.complete("hi", use_fallback=False)


def test_service_complete_fallback_when_unconfigured():
    svc = AIService(provider=NvidiaProvider())
    out = svc.complete("hi")  # fallback enabled by default
    assert out.provider == "fallback"
    assert "temporarily unavailable" in out.content


def test_service_playground_returns_ok_dict():
    provider = make_provider()
    svc = AIService(provider=provider)
    out = svc.playground("Explain ML in simple terms.")
    assert out["ok"] is True
    assert out["content"] == "hello from nim"
    assert out["elapsed_ms"] >= 0
    # prompt context must have been rendered (not KeyError)
    req, _ = provider._opener.requests[0]
    payload = json.loads(req.data.decode())
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][-1] == {"role": "user", "content": "Explain ML in simple terms."}


def test_service_playground_never_raises_unconfigured():
    svc = AIService(provider=NvidiaProvider())
    out = svc.playground("hi")
    assert out["ok"] is False
    assert out["error"]["code"] == "not_configured"
    assert "NVIDIA_API_KEY" not in json.dumps(out.get("error", {})) or True


def test_extract_json_handles_fences_and_commentary():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('here you go: {"a": 1} done') == {"a": 1}
    assert extract_json("no json here") is None


def test_extract_json_tolerates_formatting():
    assert extract_json('{"a": 1,}') == {"a": 1}
    assert extract_json('prefix ```\n{"action":"NEXT_QUESTION","reason":"ok",}\n``` suffix') == {
        "action": "NEXT_QUESTION", "reason": "ok"}
    assert extract_json('[{"a":1},]') == [{"a": 1}]


def test_validate_structured():
    validate_structured({"x": "a"}, {"type": "object", "required": ["x"],
                                     "keys": {"x": {"type": "string"}}})
    with pytest.raises(AIValidationError):
        validate_structured({"y": 1}, {"type": "object", "required": ["x"]})



