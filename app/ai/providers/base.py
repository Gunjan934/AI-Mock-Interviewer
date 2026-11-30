"""AI provider interface.

The NVIDIA NIM provider implements this small contract: send chat messages
and report a credential-free health snapshot. Question generation and
answer evaluation live in ``app.ai.services`` and call ``complete()``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ChatMessage:
    """One chat message in OpenAI-compatible form."""

    role: str  # system | user | assistant
    content: str


@dataclass
class ChatResult:
    """Normalised chat-completion result."""

    content: str
    model: str
    provider: str = "nvidia"
    usage: dict | None = None
    raw: dict | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "content": self.content,
            "model": self.model,
            "provider": self.provider,
            "usage": self.usage,
        }


class BaseAIProvider(ABC):
    """Common contract for every AI provider."""

    name: str = "base"

    @abstractmethod
    def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        json_mode: bool = False,
        timeout: float | None = None,
    ) -> ChatResult:
        """Send *messages* and return a normalised completion."""
        raise NotImplementedError

    def complete(self, prompt: str, *, system: str = "", **kwargs) -> ChatResult:
        """Convenience wrapper for a single user prompt."""
        messages: list[ChatMessage] = []
        if system:
            messages.append(ChatMessage(role="system", content=system))
        messages.append(ChatMessage(role="user", content=prompt))
        return self.chat(messages, **kwargs)

    @abstractmethod
    def health(self) -> dict:
        """Return a credential-free status snapshot."""
        raise NotImplementedError
