"""Interview Knowledge Gap Detector models.

All rows are strictly user-owned: every query in the feature's services is
filtered by ``user_id`` (directly or through the parent analysis). Deleting an
analysis cascades its documents, pages, skills, evidence, learning topics and
questions; the uploaded files are removed explicitly by the service before the
row is deleted.

The old ``knowledge_documents`` / ``knowledge_pages`` tables from the removed
Knowledge Base are intentionally left untouched in existing databases (no
destructive migration); nothing in the application reads them anymore.
"""
from __future__ import annotations

from datetime import datetime, timezone

from app.extensions import db


def _utcnow():
    return datetime.now(timezone.utc)


# --- Analysis lifecycle -----------------------------------------------------
ANALYSIS_PENDING = "PENDING"
ANALYSIS_PROCESSING = "PROCESSING"
ANALYSIS_COMPLETED = "COMPLETED"
ANALYSIS_FAILED = "FAILED"
ANALYSIS_STATUSES = {ANALYSIS_PENDING, ANALYSIS_PROCESSING, ANALYSIS_COMPLETED, ANALYSIS_FAILED}

# --- Document types ---------------------------------------------------------
DOC_RESUME = "resume"
DOC_JOB_DESCRIPTION = "job_description"
DOC_SUPPORTING = "supporting"
DOCUMENT_TYPES = {DOC_RESUME, DOC_JOB_DESCRIPTION, DOC_SUPPORTING}

# --- Evidence classification ------------------------------------------------
STATUS_STRONG = "strong"
STATUS_PARTIAL = "partial"
STATUS_NEEDS_VERIFICATION = "needs_verification"
STATUS_NOT_DEMONSTRATED = "not_demonstrated"
SKILL_STATUSES = {
    STATUS_STRONG,
    STATUS_PARTIAL,
    STATUS_NEEDS_VERIFICATION,
    STATUS_NOT_DEMONSTRATED,
}
STATUS_LABELS = {
    STATUS_STRONG: "Strong evidence",
    STATUS_PARTIAL: "Partial evidence",
    STATUS_NEEDS_VERIFICATION: "Needs verification",
    STATUS_NOT_DEMONSTRATED: "Not demonstrated",
}

IMPORTANCE_REQUIRED = "required"
IMPORTANCE_PREFERRED = "preferred"

PRIORITY_HIGH = "high"
PRIORITY_MEDIUM = "medium"
PRIORITY_LOW = "low"


class GapAnalysis(db.Model):
    __tablename__ = "gap_analyses"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    job_description_id = db.Column(
        db.Integer, db.ForeignKey("job_descriptions.id", ondelete="SET NULL"), nullable=True
    )
    resume_id = db.Column(db.Integer, db.ForeignKey("resumes.id", ondelete="SET NULL"), nullable=True)

    title = db.Column(db.String(255), nullable=False, default="")
    target_role = db.Column(db.String(255), nullable=False, default="")
    job_description_text = db.Column(db.Text, nullable=False, default="")
    status = db.Column(db.String(32), nullable=False, default=ANALYSIS_PENDING, index=True)
    readiness_score = db.Column(db.Float, nullable=True)
    requirement_count = db.Column(db.Integer, nullable=False, default=0)
    strong_count = db.Column(db.Integer, nullable=False, default=0)
    partial_count = db.Column(db.Integer, nullable=False, default=0)
    needs_verification_count = db.Column(db.Integer, nullable=False, default=0)
    not_demonstrated_count = db.Column(db.Integer, nullable=False, default=0)
    summary = db.Column(db.Text, nullable=False, default="")
    error_message = db.Column(db.Text, nullable=False, default="")
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)
    updated_at = db.Column(db.DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)
    completed_at = db.Column(db.DateTime, nullable=True)

    user = db.relationship(
        "User", backref=db.backref("gap_analyses", cascade="all, delete-orphan", lazy="dynamic")
    )
    documents = db.relationship(
        "GapDocument", back_populates="analysis", cascade="all, delete-orphan", lazy="dynamic"
    )
    skills = db.relationship(
        "GapSkill", back_populates="analysis", cascade="all, delete-orphan",
        order_by="GapSkill.id", lazy="dynamic",
    )
    learning_topics = db.relationship(
        "GapLearningTopic", back_populates="analysis", cascade="all, delete-orphan",
        order_by="GapLearningTopic.order_index", lazy="dynamic",
    )
    questions = db.relationship(
        "GapQuestion", back_populates="analysis", cascade="all, delete-orphan",
        order_by="GapQuestion.id", lazy="dynamic",
    )

    __table_args__ = (
        db.Index("ix_gap_analyses_user_created", "user_id", "created_at", unique=False),
    )


class GapDocument(db.Model):
    __tablename__ = "gap_documents"

    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(
        db.Integer, db.ForeignKey("gap_analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    filename = db.Column(db.String(255), nullable=False)            # stored file name
    original_filename = db.Column(db.String(255), nullable=False)
    file_type = db.Column(db.String(32), nullable=False, default="")
    mime_type = db.Column(db.String(128), nullable=False, default="")
    file_size = db.Column(db.Integer, nullable=False, default=0)
    document_type = db.Column(db.String(32), nullable=False, default=DOC_SUPPORTING, index=True)
    total_pages = db.Column(db.Integer, nullable=False, default=0)
    total_chunks = db.Column(db.Integer, nullable=False, default=0)
    processing_status = db.Column(db.String(32), nullable=False, default=ANALYSIS_PENDING)
    error_message = db.Column(db.Text, nullable=False, default="")
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    analysis = db.relationship("GapAnalysis", back_populates="documents")
    pages = db.relationship(
        "GapPage", back_populates="document", cascade="all, delete-orphan",
        order_by="GapPage.page_number", lazy="dynamic",
    )


class GapPage(db.Model):
    """One extracted page/section of a GapDocument (page-level provenance)."""

    __tablename__ = "gap_pages"

    id = db.Column(db.Integer, primary_key=True)
    document_id = db.Column(
        db.Integer, db.ForeignKey("gap_documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    page_number = db.Column(db.Integer, nullable=False, default=1, index=True)
    section = db.Column(db.String(255), nullable=True)
    original_text = db.Column(db.Text, nullable=False, default="")
    extraction_status = db.Column(db.String(32), nullable=False, default="EXTRACTED")
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    document = db.relationship("GapDocument", back_populates="pages")


class GapSkill(db.Model):
    """One job requirement plus its evidence-based classification."""

    __tablename__ = "gap_skills"

    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(
        db.Integer, db.ForeignKey("gap_analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    skill = db.Column(db.String(255), nullable=False)
    category = db.Column(db.String(64), nullable=False, default="Other")
    importance = db.Column(db.String(16), nullable=False, default=IMPORTANCE_REQUIRED)
    kind = db.Column(db.String(16), nullable=False, default="skill")  # skill|soft|experience|education
    status = db.Column(db.String(32), nullable=False, default=STATUS_NOT_DEMONSTRATED, index=True)
    score = db.Column(db.Float, nullable=False, default=0.0)  # 0..1 evidence strength
    evidence_count = db.Column(db.Integer, nullable=False, default=0)
    evidence_summary = db.Column(db.Text, nullable=False, default="")
    gap_reason = db.Column(db.Text, nullable=False, default="")
    why_it_matters = db.Column(db.Text, nullable=False, default="")
    learn_recommendation = db.Column(db.Text, nullable=False, default="")
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    analysis = db.relationship("GapAnalysis", back_populates="skills")
    evidence = db.relationship(
        "GapEvidence", back_populates="skill", cascade="all, delete-orphan",
        order_by="GapEvidence.id", lazy="dynamic",
    )


class GapEvidence(db.Model):
    """A retrieved passage that supports (or fails to support) a requirement."""

    __tablename__ = "gap_evidence"

    id = db.Column(db.Integer, primary_key=True)
    skill_id = db.Column(
        db.Integer, db.ForeignKey("gap_skills.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_id = db.Column(
        db.Integer, db.ForeignKey("gap_documents.id", ondelete="SET NULL"), nullable=True
    )
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    page_number = db.Column(db.Integer, nullable=True)
    section = db.Column(db.String(255), nullable=True)
    excerpt = db.Column(db.Text, nullable=False, default="")
    similarity = db.Column(db.Float, nullable=True)
    match_type = db.Column(db.String(16), nullable=False, default="semantic")  # semantic|keyword|hybrid
    document_name = db.Column(db.String(255), nullable=False, default="")
    document_type = db.Column(db.String(32), nullable=False, default="")
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    skill = db.relationship("GapSkill", back_populates="evidence")


class GapLearningTopic(db.Model):
    __tablename__ = "gap_learning_topics"

    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(
        db.Integer, db.ForeignKey("gap_analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    skill_id = db.Column(db.Integer, db.ForeignKey("gap_skills.id", ondelete="SET NULL"), nullable=True)
    order_index = db.Column(db.Integer, nullable=False, default=0)
    priority = db.Column(db.String(16), nullable=False, default=PRIORITY_MEDIUM, index=True)
    topic = db.Column(db.String(255), nullable=False)
    why_it_matters = db.Column(db.Text, nullable=False, default="")
    concepts = db.Column(db.JSON, nullable=False, default=list)
    exercise = db.Column(db.Text, nullable=False, default="")
    expected_outcome = db.Column(db.Text, nullable=False, default="")
    related_questions = db.Column(db.JSON, nullable=False, default=list)
    completed = db.Column(db.Boolean, nullable=False, default=False)
    completed_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    analysis = db.relationship("GapAnalysis", back_populates="learning_topics")


class GapQuestion(db.Model):
    __tablename__ = "gap_questions"

    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(
        db.Integer, db.ForeignKey("gap_analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    skill_id = db.Column(db.Integer, db.ForeignKey("gap_skills.id", ondelete="SET NULL"), nullable=True)
    skill = db.Column(db.String(255), nullable=False, default="")
    question = db.Column(db.Text, nullable=False)
    difficulty = db.Column(db.String(32), nullable=False, default="standard")
    rationale = db.Column(db.Text, nullable=False, default="")
    source = db.Column(db.String(16), nullable=False, default="template")  # llm|template
    created_at = db.Column(db.DateTime, nullable=False, default=_utcnow)

    analysis = db.relationship("GapAnalysis", back_populates="questions")
