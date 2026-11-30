"""InterviewAudioAnalysis: speech-delivery feedback for one answer.

Separate from CONTENT evaluation (existing AnswerEvaluation). These are
constructive delivery signals derived from transcript + timing + (optional)
browser audio metrics. NEVER measures emotion, confidence, honesty, intelligence
or personality; never reduces technical correctness; never identity.
"""
from datetime import datetime, timezone

from app.extensions import db


class InterviewAudioAnalysis(db.Model):
    __tablename__ = "interview_audio_analyses"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    interview_session_id = db.Column(
        db.Integer, db.ForeignKey("interview_sessions.id"), nullable=False, index=True
    )
    question_id = db.Column(db.Integer, db.ForeignKey("session_questions.id"), nullable=True, index=True)
    transcript_id = db.Column(db.Integer, db.ForeignKey("interview_transcripts.id"), nullable=True)

    answer_duration_seconds = db.Column(db.Float, nullable=True)
    speaking_duration_seconds = db.Column(db.Float, nullable=True)
    speaking_pace_wpm = db.Column(db.Float, nullable=True)     # words per minute (speaking time)
    word_count = db.Column(db.Integer, nullable=True)
    pause_information = db.Column(db.JSON, nullable=True)      # {long_pause_count, total_pause_seconds, pauses:[...]}
    filler_word_count = db.Column(db.Integer, nullable=True)
    filler_word_examples = db.Column(db.JSON, nullable=True)
    repeated_word_count = db.Column(db.Integer, nullable=True)
    repeated_word_examples = db.Column(db.JSON, nullable=True)
    clarity_feedback = db.Column(db.Text, nullable=True)
    delivery_feedback = db.Column(db.Text, nullable=True)
    areas_for_improvement = db.Column(db.JSON, nullable=True)
    analysis_status = db.Column(db.String(32), nullable=False, default="completed")
    # what was actually measurable (honesty about limits)
    measured_signals = db.Column(db.JSON, nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict:
        return {
            "id": self.id, "interview_session_id": self.interview_session_id,
            "question_id": self.question_id, "transcript_id": self.transcript_id,
            "answer_duration_seconds": self.answer_duration_seconds,
            "speaking_duration_seconds": self.speaking_duration_seconds,
            "speaking_pace_wpm": self.speaking_pace_wpm, "word_count": self.word_count,
            "pause_information": self.pause_information,
            "filler_word_count": self.filler_word_count, "filler_word_examples": self.filler_word_examples,
            "repeated_word_count": self.repeated_word_count, "repeated_word_examples": self.repeated_word_examples,
            "clarity_feedback": self.clarity_feedback, "delivery_feedback": self.delivery_feedback,
            "areas_for_improvement": self.areas_for_improvement,
            "analysis_status": self.analysis_status, "measured_signals": self.measured_signals,
        }
