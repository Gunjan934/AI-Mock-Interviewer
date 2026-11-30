"""InterviewRecording: private webcam recording metadata for a mock interview.

Video binary data is NEVER stored in the database; only a server-generated
relative storage key (`video_path`) under the private recordings directory is
kept. Access is restricted to the owning user via secure routes.
"""
from datetime import datetime, timezone

from app.extensions import db

# --- recording_status values -------------------------------------------------
RECORDING_PENDING = "pending"        # row created, no media bytes yet
RECORDING_IN_PROGRESS = "recording"  # chunks being received
RECORDING_PAUSED = "paused"
RECORDING_COMPLETED = "completed"    # full recording saved + validated
RECORDING_INCOMPLETE = "incomplete"  # interrupted; partial data retained safely
RECORDING_FAILED = "failed"          # upload/validation failed; not claimed saved
VALID_RECORDING_STATUS = {
    RECORDING_PENDING, RECORDING_IN_PROGRESS, RECORDING_PAUSED,
    RECORDING_COMPLETED, RECORDING_INCOMPLETE, RECORDING_FAILED,
}

# --- analysis_status values --------------------------------------------------
ANALYSIS_PENDING = "pending"
ANALYSIS_ANALYZING = "analyzing"
ANALYSIS_COMPLETED = "completed"
ANALYSIS_FAILED = "failed"
ANALYSIS_SKIPPED = "skipped"
ANALYSIS_UNSUPPORTED = "unsupported"
VALID_ANALYSIS_STATUS = {
    ANALYSIS_PENDING, ANALYSIS_ANALYZING, ANALYSIS_COMPLETED,
    ANALYSIS_FAILED, ANALYSIS_SKIPPED, ANALYSIS_UNSUPPORTED,
}


class InterviewRecording(db.Model):
    __tablename__ = "interview_recordings"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    interview_session_id = db.Column(
        db.Integer, db.ForeignKey("interview_sessions.id"), nullable=False, index=True
    )
    # Server-generated relative key inside the private recordings directory.
    # Never a client-supplied path; never exposed in API responses.
    video_path = db.Column(db.String(255), nullable=True)
    original_filename = db.Column(db.String(255), nullable=True)  # display only; sanitized
    duration_seconds = db.Column(db.Float, nullable=True)
    file_size = db.Column(db.Integer, nullable=False, default=0)
    mime_type = db.Column(db.String(128), nullable=True)
    recording_status = db.Column(db.String(32), nullable=False, default=RECORDING_PENDING, index=True)
    analysis_status = db.Column(db.String(32), nullable=False, default=ANALYSIS_PENDING)
    monitoring_summary = db.Column(db.JSON, nullable=True)
    monitoring_events = db.Column(db.JSON, nullable=True, default=list)
    chunks_received = db.Column(db.Integer, nullable=False, default=0)
    checksum = db.Column(db.String(64), nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    user = db.relationship("User", back_populates="recordings")
    session = db.relationship("InterviewSession", back_populates="recording", uselist=False)

    def to_dict(self) -> dict:
        """Public-safe representation; NEVER leaks `video_path`/storage paths."""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "interview_session_id": self.interview_session_id,
            "original_filename": self.original_filename,
            "duration_seconds": self.duration_seconds,
            "file_size": self.file_size,
            "mime_type": self.mime_type,
            "recording_status": self.recording_status,
            "analysis_status": self.analysis_status,
            "monitoring_summary": self.monitoring_summary,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
