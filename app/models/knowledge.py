"""Knowledge base document models for Phase 6 RAG."""
from __future__ import annotations

from datetime import datetime, timezone

from app.extensions import db

STATUS_PENDING = "PENDING"
STATUS_PROCESSING = "PROCESSING"
STATUS_COMPLETED = "COMPLETED"
STATUS_FAILED = "FAILED"
VALID_STATUSES = {STATUS_PENDING, STATUS_PROCESSING, STATUS_COMPLETED, STATUS_FAILED}


class KnowledgeDocument(db.Model):
    __tablename__ = "knowledge_documents"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    file_type = db.Column(db.String(32), nullable=False)
    file_size = db.Column(db.Integer, nullable=False, default=0)
    mime_type = db.Column(db.String(128), default="")
    collection = db.Column(db.String(128), default="default", index=True)
    processing_status = db.Column(db.String(32), default=STATUS_PENDING, index=True)
    total_pages = db.Column(db.Integer, default=0)
    total_chunks = db.Column(db.Integer, default=0)
    embedding_model = db.Column(db.String(255), default="")
    error_message = db.Column(db.Text, default="")
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    user = db.relationship("User", backref=db.backref("knowledge_documents", lazy="dynamic"))
