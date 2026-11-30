"""InterviewMonitoringEvent: a single timestamped monitoring event.

Combines OpenCV camera events + browser events (tab visibility, window focus,
screen-sharing interruptions, camera disconnection, microphone disconnection).
Neutral event types only; an event is NOT proof of misconduct.
"""
from datetime import datetime, timezone

from app.extensions import db

# Event types (neutral). Kept as plain strings for forward-compatibility.
EVENT_FACE_NOT_DETECTED = "face_not_detected"
EVENT_MULTIPLE_FACES = "multiple_faces_detected"
EVENT_ATTENTION_CHANGE = "possible_attention_change"
EVENT_EXTENDED_ABSENCE = "extended_camera_absence"
EVENT_TAB_HIDDEN = "tab_hidden"
EVENT_TAB_VISIBLE = "tab_visible"
EVENT_WINDOW_BLUR = "window_blur"
EVENT_WINDOW_FOCUS = "window_focus"
EVENT_SCREEN_SHARING_STARTED = "screen_sharing_started"
EVENT_SCREEN_SHARING_STOPPED = "screen_sharing_stopped"
EVENT_SCREEN_SHARING_INTERRUPTED = "screen_sharing_interrupted"
EVENT_CAMERA_DISCONNECTED = "camera_disconnected"
EVENT_CAMERA_RECONNECTED = "camera_reconnected"
EVENT_MICROPHONE_DISCONNECTED = "microphone_disconnected"
EVENT_RECORDING_ERROR = "recording_error"
EVENT_RECORDING_INCOMPLETE = "recording_incomplete"


class InterviewMonitoringEvent(db.Model):
    __tablename__ = "interview_monitoring_events"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    interview_session_id = db.Column(
        db.Integer, db.ForeignKey("interview_sessions.id"), nullable=False, index=True
    )
    event_type = db.Column(db.String(64), nullable=False, index=True)
    label = db.Column(db.String(128), nullable=True)
    event_timestamp = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    # seconds from recording/interview start (for synchronization)
    timestamp_seconds = db.Column(db.Float, nullable=True)
    duration_seconds = db.Column(db.Float, nullable=True)
    source = db.Column(db.String(32), nullable=True)  # video | browser | screen | system
    recording_id = db.Column(db.Integer, db.ForeignKey("interview_recordings.id"), nullable=True)
    screen_recording_id = db.Column(db.Integer, db.ForeignKey("interview_screen_recordings.id"), nullable=True)
    meta = db.Column(db.JSON, nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict:
        return {
            "id": self.id, "user_id": self.user_id,
            "interview_session_id": self.interview_session_id,
            "event_type": self.event_type, "label": self.label,
            "event_timestamp": self.event_timestamp.isoformat() if self.event_timestamp else None,
            "timestamp_seconds": self.timestamp_seconds,
            "duration_seconds": self.duration_seconds,
            "source": self.source, "recording_id": self.recording_id,
            "screen_recording_id": self.screen_recording_id, "meta": self.meta,
        }
