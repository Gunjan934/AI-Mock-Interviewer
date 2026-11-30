from datetime import datetime, timezone

from app.extensions import db

VALID_ROLES = [
    "Python Developer",
    "Backend Developer",
    "Data Analyst",
    "Software Developer",
    "Machine Learning Engineer",
]
VALID_CATEGORIES = ["technical", "behavioral", "hr"]
VALID_DIFFICULTY = ["beginner", "standard", "challenging"]


class Question(db.Model):
    __tablename__ = "questions"

    id = db.Column(db.Integer, primary_key=True)
    text = db.Column(db.Text, nullable=False)
    role = db.Column(db.String(128), nullable=False, index=True)
    category = db.Column(db.String(32), nullable=False, index=True)
    difficulty = db.Column(db.String(32), default="standard", index=True)
    competency = db.Column(db.String(128), default="")
    keywords = db.Column(db.JSON, default=list)  # expected topics/keywords
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
