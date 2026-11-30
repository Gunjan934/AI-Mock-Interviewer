"""InterviewTranscript: spoken-answer transcript for one question.

Captured via browser speech-to-text (with typed fallback). Original audio/video
recording is retained separately; a transcript never replaces it. Speech
delivery feedback lives in InterviewAudioAnalysis; CONTENT scoring stays in the
existing AnswerEvaluation (camera/monitoring never affects it).
"""
from datetime import datetime, timezone

from app.extensions import db

# transcription_status values
TRANSCRIPTION_PENDING = "pending"
TRANSCRIPTION_PARTIAL = "partial"
TRANSCRIPTION_COMPLETED = "completed"
TRANSCRIPTION_FAILED = "failed"
TRANSCRIPTION_UNSUPPORTED = "unsupported"
TRANSCRIPTION_EMPTY = "empty"
VALID_TRANSCRIPTION_STATUS = {
    TRANSCRIPTION_PENDING, TRANSCRIPTION_PARTIAL, TRANSCRIPTION_COMPLETED,
    TRANSCRIPTION_FAILED, TRANSCRIPTION_UNSUPPORTED, TRANSCRIPTION_EMPTY,
}

# source of transcript
SOURCE_BROWSER_SPEECH = "browser_speech"
SOURCE_MANUAL = "manual_typed"
SOURCE_SERVER_SPEECH = "server_speech"
SOURCE_MIXED = "mixed"


class InterviewTranscript(db.Model):
    __tablename__ = "interview_transcripts"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    interview_session_id = db.Column(
        db.Integer, db.ForeignKey("interview_sessions.id"), nullable=False, index=True
    )
    question_id = db.Column(db.Integer, db.ForeignKey("session_questions.id"), nullable=True, index=True)
    # The question TEXT is denormalized for durable review.
    question_text = db.Column(db.Text, nullable=True)
    transcript_text = db.Column(db.Text, nullable=False, default="")
    transcription_status = db.Column(db.String(32), nullable=False, default=TRANSCRIPTION_PENDING)
    transcription_source = db.Column(db.String(32), nullable=True)
    transcription_confidence = db.Column(db.Float, nullable=True)
    answer_started_at = db.Column(db.DateTime, nullable=True)
    answer_ended_at = db.Column(db.DateTime, nullable=True)
    answer_duration_seconds = db.Column(db.Float, nullable=True)
    # link to private recording + timing within it (sync, seconds)
    recording_id = db.Column(db.Integer, db.ForeignKey("interview_recordings.id"), nullable=True)
    recording_offset_seconds = db.Column(db.Float, nullable=True)
    # raw speech segments / metadata (JSON); never identity/emotion data
    segments = db.Column(db.JSON, nullable=True)
    meta = db.Column(db.JSON, nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(
        db.DateTime, default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    user = db.relationship("User", back_populates="transcripts")
    session = db.relationship("InterviewSession", back_populates="transcripts")

    def to_dict(self) -> dict:
        return {
            "id": self.id, "user_id": self.user_id,
            "interview_session_id": self.interview_session_id,
            "question_id": self.question_id, "question_text": self.question_text,
            "transcript_text": self.transcript_text,
            "transcription_status": self.transcription_status,
            "transcription_source": self.transcription_source,
            "transcription_confidence": self.transcription_confidence,
            "answer_started_at": self.answer_started_at.isoformat() if self.answer_started_at else None,
            "answer_ended_at": self.answer_ended_at.isoformat() if self.answer_ended_at else None,
            "answer_duration_seconds": self.answer_duration_seconds,
            "recording_id": self.recording_id,
            "recording_offset_seconds": self.recording_offset_seconds,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
