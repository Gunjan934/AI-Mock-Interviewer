from datetime import datetime, timezone

from app.extensions import db

MATCH_EVIDENCED = "evidenced"
MATCH_PARTIAL = "partially_evidenced"
MATCH_NOT = "not_evidenced"
MATCH_UNCLEAR = "unclear"
VALID_MATCH = {MATCH_EVIDENCED, MATCH_PARTIAL, MATCH_NOT, MATCH_UNCLEAR}


class JobDescription(db.Model):
    __tablename__ = "job_descriptions"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    title = db.Column(db.String(255), default="")
    raw_text = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    user = db.relationship("User", back_populates="job_descriptions")
    requirements = db.relationship(
        "JobRequirement", back_populates="job_description", cascade="all, delete-orphan"
    )


class JobRequirement(db.Model):
    __tablename__ = "job_requirements"

    id = db.Column(db.Integer, primary_key=True)
    job_description_id = db.Column(
        db.Integer, db.ForeignKey("job_descriptions.id"), nullable=False, index=True
    )
    text = db.Column(db.String(512), nullable=False)
    kind = db.Column(db.String(32), default="skill")  # skill|experience|education|keyword
    match_status = db.Column(db.String(32), default=MATCH_UNCLEAR)
    evidence = db.Column(db.Text, default="")

    job_description = db.relationship("JobDescription", back_populates="requirements")
