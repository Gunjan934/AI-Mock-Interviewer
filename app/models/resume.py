from datetime import datetime, timezone

from app.extensions import db

PROVENANCE_USER = "user_entered"
PROVENANCE_DOC = "document_extracted"
PROVENANCE_AI = "ai_suggested"
VALID_PROVENANCE = {PROVENANCE_USER, PROVENANCE_DOC, PROVENANCE_AI}


class Resume(db.Model):
    __tablename__ = "resumes"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    filename = db.Column(db.String(255), nullable=False)
    stored_filename = db.Column(db.String(255), nullable=False)
    file_size = db.Column(db.Integer, nullable=False, default=0)
    mime_type = db.Column(db.String(128), default="application/pdf")
    checksum = db.Column(db.String(64), default="")
    status = db.Column(db.String(32), default="uploaded")  # uploaded|parsed|failed
    raw_text = db.Column(db.Text, default="")
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    user = db.relationship("User", back_populates="resumes")
    facts = db.relationship("ResumeFact", back_populates="resume", cascade="all, delete-orphan")


class ResumeFact(db.Model):
    __tablename__ = "resume_facts"

    id = db.Column(db.Integer, primary_key=True)
    resume_id = db.Column(db.Integer, db.ForeignKey("resumes.id"), nullable=False, index=True)
    field_key = db.Column(db.String(64), nullable=False)  # name|email|phone|skills|education|experience
    field_value = db.Column(db.Text, default="")
    provenance = db.Column(db.String(32), default=PROVENANCE_DOC)
    confirmed = db.Column(db.Boolean, default=False)

    resume = db.relationship("Resume", back_populates="facts")
