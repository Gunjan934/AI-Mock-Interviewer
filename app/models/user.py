from datetime import datetime, timezone

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from app.extensions import db, login_manager


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    # Google OIDC subject id for safe account linking (nullable; no other change)
    google_sub = db.Column(db.String(255), nullable=True, unique=True, index=True)
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    profile = db.relationship(
        "CandidateProfile", back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    resumes = db.relationship("Resume", back_populates="user", cascade="all, delete-orphan")
    job_descriptions = db.relationship(
        "JobDescription", back_populates="user", cascade="all, delete-orphan"
    )
    sessions = db.relationship(
        "InterviewSession", back_populates="user", cascade="all, delete-orphan"
    )
    recordings = db.relationship(
        "InterviewRecording", back_populates="user", cascade="all, delete-orphan"
    )
    transcripts = db.relationship(
        "InterviewTranscript", back_populates="user", cascade="all, delete-orphan"
    )
    screen_recordings = db.relationship(
        "InterviewScreenRecording", back_populates="user", cascade="all, delete-orphan"
    )

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)


@login_manager.user_loader
def load_user(user_id: str):
    return db.session.get(User, int(user_id))
