"""Aggregate model imports so Flask-Migrate sees every table."""
from app.models.career_guidance import CareerConversation, CareerMessage  # noqa: F401
from app.models.evaluation import AnswerEvaluation  # noqa: F401
from app.models.interview import CandidateAnswer, InterviewSession, SessionQuestion  # noqa: F401
from app.models.interview_recording import InterviewRecording  # noqa: F401
from app.models.interview_transcript import InterviewTranscript  # noqa: F401
from app.models.interview_monitoring_event import InterviewMonitoringEvent  # noqa: F401
from app.models.interview_audio_analysis import InterviewAudioAnalysis  # noqa: F401
from app.models.interview_screen_recording import InterviewScreenRecording  # noqa: F401
from app.models.job_description import JobDescription, JobRequirement  # noqa: F401
from app.models.knowledge_gap import (  # noqa: F401
    GapAnalysis,
    GapDocument,
    GapEvidence,
    GapLearningTopic,
    GapPage,
    GapQuestion,
    GapSkill,
)
from app.models.profile import CandidateProfile  # noqa: F401
from app.models.question import Question  # noqa: F401
from app.models.resume import Resume, ResumeFact  # noqa: F401
from app.models.user import User  # noqa: F401

