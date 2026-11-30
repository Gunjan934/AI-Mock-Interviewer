"""Career Guidance Chatbot routes.

Thin, authenticated, CSRF-protected JSON layer. Ownership checks and all
provider/context logic live in ``app.career_guidance.services.chat_service``.
"""
from __future__ import annotations

from flask import (
    Blueprint,
    current_app,
    jsonify,
    render_template,
    request,
)
from flask_login import current_user, login_required
from sqlalchemy.exc import SQLAlchemyError

from app.ai.client import get_ai_service
from app.career_guidance.services.chat_service import (
    ChatError,
    create_conversation,
    delete_conversation,
    get_conversation,
    list_conversations,
    post_user_message,
)

bp = Blueprint("career_guidance", __name__, url_prefix="/career-guidance")

_DATABASE_ERROR = (
    "A database error occurred. Please try again.",
)


def _error(code: str, message: str, status: int):
    return jsonify({"ok": False, "error": {"code": code, "message": message}}), status


def _database_error() -> tuple:
    current_app.logger.exception("career guidance: database error")
    return _error("database_error", _DATABASE_ERROR[0], 500)


def _ai_configured() -> bool:
    try:
        return bool(getattr(get_ai_service(current_app._get_current_object()), "configured", False))
    except Exception:
        return False


@bp.route("/", methods=["GET"])
@login_required
def chat():
    active_id = request.args.get("c", type=int)
    active = get_conversation(current_user.id, active_id) if active_id else None
    return render_template(
        "career_guidance/chat.html",
        conversations=list_conversations(current_user.id),
        active_conversation=active,
        ai_configured=_ai_configured(),
    )


@bp.route("/conversations", methods=["GET"])
@login_required
def list_conversations_route():
    return jsonify({"ok": True, "conversations": list_conversations(current_user.id)})


@bp.route("/conversations", methods=["POST"])
@login_required
def new_conversation():
    try:
        conversation = create_conversation(current_user.id)
    except SQLAlchemyError:
        return _database_error()
    return jsonify({"ok": True, "conversation": conversation}), 201


@bp.route("/conversations/<int:conversation_id>", methods=["GET"])
@login_required
def conversation_detail(conversation_id: int):
    try:
        conversation = get_conversation(current_user.id, conversation_id)
    except SQLAlchemyError:
        return _database_error()
    if conversation is None:
        return _error("not_found", "Conversation not found.", 404)
    return jsonify({"ok": True, "conversation": conversation})


@bp.route("/conversations/<int:conversation_id>", methods=["DELETE"])
@login_required
def delete_conversation_route(conversation_id: int):
    try:
        deleted = delete_conversation(current_user.id, conversation_id)
    except SQLAlchemyError:
        return _database_error()
    if not deleted:
        return _error("not_found", "Conversation not found.", 404)
    return jsonify({"ok": True})


@bp.route("/conversations/<int:conversation_id>/messages", methods=["POST"])
@login_required
def send_message(conversation_id: int):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        payload = {}
    content = payload.get("content")
    if content is None:
        content = payload.get("message")
    try:
        result = post_user_message(current_user.id, conversation_id, content)
    except ChatError as exc:
        return _error(exc.code, exc.message, exc.status)
    except SQLAlchemyError:
        return _database_error()
    return jsonify({"ok": True, **result})
