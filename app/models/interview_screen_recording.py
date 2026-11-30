"""InterviewScreenRecording: separate, private screen-sharing recording.

Explicit permission required (getDisplayMedia + separate consent). Stored
privately; ownership verified; secure authenticated playback; synchronized
with the webcam recording via timestamps. Separate from InterviewRecording.
"""
from datetime import datetime, timezone

from app.extensions import db

SCREEN_PENDING = "pending"
SCREEN_IN_PROGRESS = "recording"
SCREEN_PAUSED = "paused"
SCREEN_COMPLETED = "completed"
SCREEN_INCOMPLETE = "incomplete"
SCREEN_FAILED = "failed"


class InterviewScreenRecording(db.Model):
    __tablename__ = "interview_screen_recordings"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    interview_session_id = db.Column(
        db.Integer, db.ForeignKey("interview_sessions.id"), nullable=False, index=True
    )
    screen_video_path = db.Column(db.String(255), nullable=True)  # private relative key
    original_filename = db.Column(db.String(255), nullable=True)
    mime_type = db.Column(db.String(128), nullable=True)
    duration_seconds = db.Column(db.Float, nullable=True)
    file_size = db.Column(db.Integer, nullable=False, default=0)
    recording_status = db.Column(db.String(32), nullable=False, default=SCREEN_PENDING, index=True)
    chunks_received = db.Column(db.Integer, nullable=False, default=0)
    checksum = db.Column(db.String(64), nullable=True)
    # synchronization with webcam recording / interview clock
    started_at_offset_seconds = db.Column(db.Float, nullable=True)
    linked_recording_id = db.Column(db.Integer, db.ForeignKey("interview_recordings.id"), nullable=True)
    consent_given = db.Column(db.Boolean, nullable=False, default=False)
    # screen-sharing events recorded as JSON summary (also as InterviewMonitoringEvent rows)
    sharing_events = db.Column(db.JSON, nullable=True, default=list)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(
        db.DateTime, default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    user = db.relationship("User", back_populates="screen_recordings")
    session = db.relationship("InterviewSession", back_populates="screen_recording", uselist=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "user_id": self.user_id,
            "interview_session_id": self.interview_session_id,
            "original_filename": self.original_filename, "mime_type": self.mime_type,
            "duration_seconds": self.duration_seconds, "file_size": self.file_size,
            "recording_status": self.recording_status, "chunks_received": self.chunks_received,
            "started_at_offset_seconds": self.started_at_offset_seconds,
            "linked_recording_id": self.linked_recording_id, "consent_given": self.consent_given,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
