from datetime import datetime, timezone

from app.extensions import db


class AnswerEvaluation(db.Model):
    """Answer evaluation record.

    ``baseline_v1`` (deterministic) stores relevance/keyword_coverage/
    completeness + overall. ``ai_v1`` stores multi-dimensional rubric scores
    (correctness, relevance, completeness, clarity, practical_understanding),
    backend-computed weighted overall, and structured evidence-based feedback
    in ``details`` (JSON). Existing rows remain valid.
    """

    __tablename__ = "answer_evaluations"

    id = db.Column(db.Integer, primary_key=True)
    answer_id = db.Column(
        db.Integer, db.ForeignKey("candidate_answers.id"), unique=True, nullable=False
    )
    relevance = db.Column(db.Float, default=0.0)  # 0-5
    keyword_coverage = db.Column(db.Float, default=0.0)  # 0-5 (baseline)
    completeness = db.Column(db.Float, default=0.0)  # 0-5
    correctness = db.Column(db.Float, default=0.0)  # 0-5 (ai_v1)
    clarity = db.Column(db.Float, default=0.0)  # 0-5 (ai_v1)
    practical_understanding = db.Column(db.Float, default=0.0)  # 0-5 (ai_v1)
    overall = db.Column(db.Float, default=0.0)  # 0-5 (backend-computed)
    strengths = db.Column(db.Text, default="")
    improvements = db.Column(db.Text, default="")
    details = db.Column(db.JSON, nullable=True)  # structured ai_v1 feedback
    evaluator_version = db.Column(db.String(64), default="baseline_v1")
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    answer = db.relationship("CandidateAnswer", back_populates="evaluation")
