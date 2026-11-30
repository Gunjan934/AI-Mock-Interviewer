from datetime import datetime, timezone

from app.extensions import db


class CandidateProfile(db.Model):
    __tablename__ = "candidate_profiles"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), unique=True, nullable=False)
    full_name = db.Column(db.String(255), default="", nullable=False)
    phone = db.Column(db.String(64), default="")
    education = db.Column(db.Text, default="")
    experience_years = db.Column(db.Float, default=0.0)
    experience_text = db.Column(db.Text, default="")
    skills = db.Column(db.JSON, default=list)  # list[str]
    projects = db.Column(db.Text, default="")
    certifications = db.Column(db.Text, default="")
    preferred_role = db.Column(db.String(128), default="")
    industry = db.Column(db.String(128), default="")
    seniority = db.Column(db.String(32), default="entry")
    preferred_language = db.Column(db.String(16), default="en")
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    user = db.relationship("User", back_populates="profile")

    def completion_percent(self) -> int:
        fields = [
            self.full_name, self.phone, self.education, self.experience_text,
            self.skills, self.projects, self.preferred_role, self.seniority,
        ]
        filled = 0
        for f in fields:
            if f and (not isinstance(f, list) or len(f) > 0):
                filled += 1
        return int(filled / len(fields) * 100)
