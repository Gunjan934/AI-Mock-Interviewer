"""Conversation management and AI reply generation for career guidance.

Every operation resolves the conversation through ``_get_owned`` which filters
by both id and the authenticated user id. A caller therefore cannot read,
update, delete or append to another user's conversation by changing an id.

Candidate context is built from the authenticated user's own data only, and the
existing NVIDIA ``AIService`` is reused — no second provider is created here.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from flask import current_app

from app.ai.client import get_ai_service
from app.ai.exceptions import AIProviderError
from app.career_guidance.services.context_service import build_chat_context
from app.career_guidance.services.prompt_service import (
    build_system_prompt,
    build_user_prompt,
    detect_intent,
)
from app.extensions import db
from app.models.career_guidance import (
    VALID_MESSAGE_ROLES,
    CareerConversation,
    CareerMessage,
)

MAX_MESSAGE_LENGTH = 4000
TITLE_LENGTH = 80
_WS = re.compile(r"\s+")


class ChatError(ValueError):
    """Controlled, user-safe error with an HTTP status for route mapping."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def _get_owned(user_id: int, conversation_id: int) -> CareerConversation | None:
    """Ownership gate used by EVERY conversation operation."""
    return CareerConversation.query.filter_by(
        id=conversation_id, user_id=user_id
    ).first()


def _message_dict(message: CareerMessage) -> dict[str, Any]:
    return {
        "id": message.id,
        "role": message.role,
        "content": message.content,
        "created_at": message.created_at.isoformat() if message.created_at else None,
    }


def _conversation_dict(conversation: CareerConversation) -> dict[str, Any]:
    return {
        "id": conversation.id,
        "title": conversation.title or "New conversation",
        "created_at": conversation.created_at.isoformat() if conversation.created_at else None,
        "updated_at": conversation.updated_at.isoformat() if conversation.updated_at else None,
    }


def list_conversations(user_id: int) -> list[dict[str, Any]]:
    rows = (CareerConversation.query
            .filter_by(user_id=user_id)
            .order_by(CareerConversation.updated_at.desc(), CareerConversation.id.desc())
            .limit(50)
            .all())
    return [_conversation_dict(row) for row in rows]


def create_conversation(user_id: int) -> dict[str, Any]:
    conversation = CareerConversation(user_id=user_id, title=None)
    db.session.add(conversation)
    db.session.commit()
    return _conversation_dict(conversation)


def get_conversation(user_id: int, conversation_id: int) -> dict[str, Any] | None:
    conversation = _get_owned(user_id, conversation_id)
    if conversation is None:
        return None
    payload = _conversation_dict(conversation)
    payload["messages"] = [_message_dict(m) for m in conversation.messages.all()]
    return payload


def delete_conversation(user_id: int, conversation_id: int) -> bool:
    conversation = _get_owned(user_id, conversation_id)
    if conversation is None:
        return False
    db.session.delete(conversation)  # ORM cascade removes messages; DB cascade also set
    db.session.commit()
    return True


def _validate_content(content: Any) -> str:
    if not isinstance(content, str):
        raise ChatError("invalid_message", "Message must be text.")
    cleaned = content.strip()
    if not cleaned:
        raise ChatError("empty_message", "Please enter a message before sending.")
    if len(cleaned) > MAX_MESSAGE_LENGTH:
        raise ChatError(
            "message_too_long",
            f"Message is too long (maximum {MAX_MESSAGE_LENGTH} characters).",
            status=413,
        )
    return cleaned


def _title_from_message(content: str) -> str:
    flat = _WS.sub(" ", content).strip()
    if len(flat) > TITLE_LENGTH:
        return flat[:TITLE_LENGTH].rstrip() + "…"
    return flat or "New conversation"


def _add_message(conversation: CareerConversation, role: str, content: str) -> CareerMessage:
    if role not in VALID_MESSAGE_ROLES:
        raise ChatError("invalid_role", f"Unsupported message role: {role!r}")
    message = CareerMessage(
        conversation_id=conversation.id,
        role=role,
        content=content,
        created_at=datetime.now(timezone.utc),
    )
    db.session.add(message)
    return message


def post_user_message(
    user_id: int,
    conversation_id: int,
    content: Any,
    *,
    ai_service=None,
) -> dict[str, Any]:
    """Persist a user message, generate and persist the assistant reply."""
    conversation = _get_owned(user_id, conversation_id)
    if conversation is None:
        raise ChatError("not_found", "Conversation not found.", status=404)

    text = _validate_content(content)
    previous = [
        {"role": m.role, "content": m.content}
        for m in conversation.messages.all()
    ]

    user_message = _add_message(conversation, "user", text)
    if not conversation.title:
        conversation.title = _title_from_message(text)
    db.session.commit()  # user input is kept even if the provider fails

    context = build_chat_context(user_id, recent_messages=previous)
    intent = detect_intent(text)
    system_prompt = build_system_prompt(context, intent)
    user_prompt = build_user_prompt(text, previous)

    service = ai_service or get_ai_service(current_app._get_current_object())
    try:
        result = service.complete(
            user_prompt,
            system=system_prompt,
            temperature=0.6,
            max_tokens=800,
            use_fallback=False,
        )
        reply = str(getattr(result, "content", "") or "").strip()
    except AIProviderError:
        db.session.rollback()
        raise ChatError(
            "ai_unavailable",
            "The career advisor is temporarily unavailable. Please try again shortly.",
            status=503,
        )
    except Exception:  # never leak provider internals to the candidate
        db.session.rollback()
        raise ChatError(
            "ai_unavailable",
            "The career advisor could not generate a reply. Please try again shortly.",
            status=503,
        )

    if not reply:
        raise ChatError(
            "ai_empty",
            "The career advisor returned an empty reply. Please try again.",
            status=502,
        )

    assistant_message = _add_message(conversation, "assistant", reply)
    conversation.updated_at = datetime.now(timezone.utc)
    db.session.commit()

    return {
        "conversation": _conversation_dict(conversation),
        "user_message": _message_dict(user_message),
        "assistant_message": _message_dict(assistant_message),
        "intent": intent,
    }
