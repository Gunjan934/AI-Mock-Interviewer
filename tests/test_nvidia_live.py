"""Live NVIDIA NIM verification — ONLY runs when real credentials are set.

Never prints the API key. Skips (does not fail) when unconfigured.
Set NVIDIA_API_KEY + NVIDIA_CHAT_MODEL in .env, then:
    python -m pytest tests/test_nvidia_live.py -q -s
"""
import os

import pytest

from app.ai.client import AIService
from app.ai.providers.nvidia import NvidiaProvider

pytestmark = pytest.mark.skipif(
    not (os.environ.get("NVIDIA_API_KEY") and os.environ.get("NVIDIA_CHAT_MODEL")),
    reason="NVIDIA_API_KEY / NVIDIA_CHAT_MODEL not configured — live test pending credentials",
)


def test_live_nvidia_roundtrip():
    provider = NvidiaProvider(
        api_key=os.environ["NVIDIA_API_KEY"],
        base_url=os.environ.get("NVIDIA_API_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        model=os.environ["NVIDIA_CHAT_MODEL"],
        timeout=60,
        max_retries=1,
    )
    assert provider.configured
    svc = AIService(provider=provider)
    out = svc.playground(
        "Explain the difference between supervised and unsupervised machine learning in simple terms.",
        use_fallback=False,
    )
    assert out["ok"] is True, out
    assert out["content"].strip()
    assert out["content"]  # displayed via playground API in live check
