from datetime import datetime, timezone

from app.extensions import db

STATUS_CREATED = "created"
STATUS_ACTIVE = "active"
STATUS_PAUSED = "paused"
STATUS_COMPLETED = "completed"
STATUS_CANCELLED = "cancelled"


class InterviewSession(db.Model):
    __tablename__ = "interview_sessions"

    # AI interview types (Phase 2 refinement): resume | general |
    # None for legacy bank sessions.
    MODE_RESUME = "resume"
    MODE_GENERAL = "general"
    VALID_MODES = {MODE_RESUME, MODE_GENERAL}

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    job_description_id = db.Column(db.Integer, db.ForeignKey("job_descriptions.id"), nullable=True)
    role = db.Column(db.String(128), nullable=False)
    # Optional user-facing display title (rename). NEVER overwrites `role`.
    # Falls back to `role` when empty. No schema impact on answers/evaluations.
    title = db.Column(db.String(255), nullable=True)
    category = db.Column(db.String(32), nullable=False)  # technical|behavioral|hr|mixed
    difficulty = db.Column(db.String(32), default="standard")
    num_questions = db.Column(db.Integer, default=5)
    language = db.Column(db.String(16), default="en")
    status = db.Column(db.String(32), default=STATUS_CREATED, index=True)
    current_index = db.Column(db.Integer, default=0)
    # Phase 2 (AI mode): True when questions are NVIDIA-generated (with
    # question-bank fallback per question). ai_model records the model that
    # produced this session's dynamic questions (None for bank sessions).
    ai_mode = db.Column(db.Boolean, default=False, nullable=False)
    ai_model = db.Column(db.String(128), nullable=True)
    # Phase 2 refinement: AI interview type (resume | general | None for
    # legacy bank sessions) and optional general-mode topic filter.
    ai_interview_type = db.Column(db.String(16), nullable=True)
    topic = db.Column(db.String(128), default="", nullable=True)
    overall_score = db.Column(db.Float, nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    started_at = db.Column(db.DateTime, nullable=True)
    completed_at = db.Column(db.DateTime, nullable=True)
    # --- Interview integrity / device-check state (additive; optional) -------
    # Records that the candidate passed the pre-interview camera + consent
    # gate server-side. The server cannot inspect a browser MediaStream; it
    # validates explicit confirmation + consent + state, not the device itself.
    camera_verified_at = db.Column(db.DateTime, nullable=True)
    consent_accepted_at = db.Column(db.DateTime, nullable=True)
    mic_ready = db.Column(db.Boolean, default=False, nullable=True)
    screen_sharing = db.Column(db.Boolean, default=False, nullable=True)

    user = db.relationship("User", back_populates="sessions")
    # The job_description_id column has always existed as a foreign key, but
    # there was no ORM relationship. This one-way relationship lets Python
    # code reach the JD object; it adds no column and changes no schema.
    job_description = db.relationship("JobDescription")
    turns = db.relationship(
        "SessionQuestion", back_populates="session", cascade="all, delete-orphan",
        order_by="SessionQuestion.sequence",
    )
    # Optional webcam recording for this session (camera feature). One-to-one;
    # adding this relationship changes no existing column. The recording row
    # is removed (and its private file deleted) explicitly by the user, never
    # implicitly when a session is deleted in the existing workflow.
    recording = db.relationship(
        "InterviewRecording", back_populates="session", uselist=False,
    )
    transcripts = db.relationship(
        "InterviewTranscript", back_populates="session",
        order_by="InterviewTranscript.id",
    )
    screen_recording = db.relationship(
        "InterviewScreenRecording", back_populates="session", uselist=False,
    )
    audio_analyses = db.relationship(
        "InterviewAudioAnalysis", primaryjoin="InterviewSession.id==InterviewAudioAnalysis.interview_session_id", viewonly=True,
    )


class SessionQuestion(db.Model):
    """One question slot in a session (the 'InterviewQuestion' record)."""

    __tablename__ = "session_questions"

    # Source values (Phase 2): bank | ai_generated | follow_up | bank_fallback
    SOURCE_BANK = "bank"
    SOURCE_AI = "ai_generated"
    SOURCE_FOLLOW_UP = "follow_up"
    SOURCE_BANK_FALLBACK = "bank_fallback"
    VALID_SOURCES = {SOURCE_BANK, SOURCE_AI, SOURCE_FOLLOW_UP, SOURCE_BANK_FALLBACK}

    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(
        db.Integer, db.ForeignKey("interview_sessions.id"), nullable=False, index=True
    )
    question_id = db.Column(db.Integer, db.ForeignKey("questions.id"), nullable=True)
    sequence = db.Column(db.Integer, nullable=False)
    question_text = db.Column(db.Text, nullable=False)
    keywords = db.Column(db.JSON, default=list)
    is_follow_up = db.Column(db.Boolean, default=False)
    # Phase 2: provenance of this question slot + AI metadata (reason,
    # expected concepts, evaluation focus, question type, skill, ...).
    source = db.Column(db.String(32), default=SOURCE_BANK, nullable=False)
    ai_metadata = db.Column(db.JSON, nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    session = db.relationship("InterviewSession", back_populates="turns")
    question = db.relationship("Question")
    answer = db.relationship(
        "CandidateAnswer", back_populates="turn", uselist=False, cascade="all, delete-orphan"
    )


class CandidateAnswer(db.Model):
    __tablename__ = "candidate_answers"

    id = db.Column(db.Integer, primary_key=True)
    turn_id = db.Column(
        db.Integer, db.ForeignKey("session_questions.id"), unique=True, nullable=False
    )
    answer_text = db.Column(db.Text, nullable=False)
    skipped = db.Column(db.Boolean, default=False)
    idempotency_key = db.Column(db.String(128), default="")
    submitted_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    turn = db.relationship("SessionQuestion", back_populates="answer")
    evaluation = db.relationship(
        "AnswerEvaluation", back_populates="answer", uselist=False,
        cascade="all, delete-orphan",
    )
