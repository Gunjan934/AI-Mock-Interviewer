"""Conversation persistence for the Career Guidance Chatbot.

All rows are strictly user-owned. Every read/write in the chatbot service must
filter through ``CareerConversation.user_id == current_user.id``; a bare lookup
by conversation id is never sufficient. Deleting a conversation cascades its
messages both in the ORM and at the database level.
"""
from datetime import datetime, timezone

from app.extensions import db


def _utcnow():
    """Timezone-aware UTC timestamp, matching the existing model convention."""
    return datetime.now(timezone.utc)


VALID_MESSAGE_ROLES = ("user", "assistant")


class CareerConversation(db.Model):
    __tablename__ = "career_conversations"

    id = db.Column(db.Integer, primary_key=True)
    # No separate index=True: the composite index below already has user_id as
    # its leftmost column, so a second index would be redundant.
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    title = db.Column(db.String(200), nullable=True)  # set from first user message
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)
    updated_at = db.Column(
        db.DateTime, nullable=False, default=_utcnow, onupdate=_utcnow
    )

    user = db.relationship(
        "User",
        backref=db.backref(
            "career_conversations",
            cascade="all, delete-orphan",
            lazy="dynamic",
        ),
    )
    messages = db.relationship(
        "CareerMessage",
        back_populates="conversation",
        cascade="all, delete-orphan",
        lazy="dynamic",
        order_by="CareerMessage.id",
    )

    __table_args__ = (
        db.Index(
            "ix_career_conversations_user_updated",
            "user_id",
            "updated_at",
            unique=False,
        ),
    )


class CareerMessage(db.Model):
    __tablename__ = "career_messages"

    id = db.Column(db.Integer, primary_key=True)
    # No separate index=True: the composite index below covers conversation_id.
    conversation_id = db.Column(
        db.Integer,
        db.ForeignKey("career_conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    role = db.Column(db.String(16), nullable=False)  # 'user' | 'assistant'
    content = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    conversation = db.relationship("CareerConversation", back_populates="messages")

    __table_args__ = (
        db.Index(
            "ix_career_messages_conversation_id",
            "conversation_id",
            "id",
            unique=False,
        ),
        db.CheckConstraint(
            "role IN ('user', 'assistant')",
            name="ck_career_messages_role",
        ),
    )
