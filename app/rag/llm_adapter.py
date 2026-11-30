"""LangChain adapter around the existing NVIDIA-backed ``AIService``.

The application's NVIDIA integration (``app.ai.client.AIService`` /
``NvidiaProvider``, model ``nvidia/nemotron-3.5-bolt-e4b``) is the single LLM
integration used across Intervia. To plug it into LangChain LCEL chains, this
module implements ``langchain_core``'s ``BaseChatModel`` — the canonical
LangChain chat-model adapter — without creating a second, competing NVIDIA
client.

Mapping (LangChain → AIService):

* ``messages``            -> ``AIService.complete(prompt, system=...)``
* ``stop``                -> ignored (the NIM endpoint does not support it here)
* result                  -> ``AIMessage`` inside a ``ChatResult``
"""
from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.ai.client import get_ai_service


class NvidiaLangChainAdapter(BaseChatModel):
    """A LangChain chat model that forwards calls to ``AIService`` (NVIDIA NIM)."""

    service: Any  # the AIService instance (see ``get_llm_adapter``)

    @property
    def _llm_type(self) -> str:
        return "nvidia-nim-langchain-adapter"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # AIService uses system + user messages; LangChain may pass one message.
        system = "\n".join((m.content or "") for m in messages if m.type == "system")
        user = "\n".join((m.content or "") for m in messages if m.type != "system")
        result = self.service.complete(user, system=system, **kwargs)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=result.content))],
            llm_output={"model": result.model, "provider": result.provider, "usage": result.usage},
        )


def get_llm_adapter(app=None) -> NvidiaLangChainAdapter:
    """Build the LangChain chat model from the app-bound ``AIService``."""
    return NvidiaLangChainAdapter(service=get_ai_service(app))
