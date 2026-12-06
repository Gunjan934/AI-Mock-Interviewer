from datetime import date

from flask import Blueprint, render_template
from flask_login import current_user, login_required
from app.models.interview import (
    STATUS_ACTIVE,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_CREATED,
    STATUS_PAUSED,
    InterviewSession,
)
from app.models.job_description import JobDescription
from app.models.knowledge_gap import GapAnalysis
from app.models.profile import CandidateProfile
from app.models.resume import Resume

bp = Blueprint("dashboard", __name__, url_prefix="/dashboard")


@bp.route("/", methods=["GET"])
@login_required
def index():
    sessions = InterviewSession.query.filter_by(user_id=current_user.id).order_by(
        InterviewSession.id.desc()).all()
    completed = [s for s in sessions if s.status == STATUS_COMPLETED]
    scores = [s.overall_score for s in completed if s.overall_score is not None]
    avg = round(sum(scores) / len(scores), 2) if scores else None
    profile = CandidateProfile.query.filter_by(user_id=current_user.id).first()
    resume = Resume.query.filter_by(user_id=current_user.id).order_by(Resume.id.desc()).first()
    jd_count = JobDescription.query.filter_by(user_id=current_user.id).count()
    recent = sessions[:5]

    # Real-data preparation metrics (0..1 / 0..100) shown on the dashboard.
    resume_ready = 1.0 if (resume and (resume.raw_text or resume.status == "parsed")) else 0.0
    profile_pct = profile.completion_percent() if profile else 0
    jd_ready = 1.0 if jd_count else 0.0
    interview_ready = 1.0 if completed else 0.0
    skill_count = len([s for s in (profile.skills or []) if s]) if profile else 0
    skill_bar = min(skill_count * 10, 100)
    progress = int(round((resume_ready + profile_pct / 100 + jd_ready + interview_ready) / 4 * 100))
    active_count = sum(
        1 for s in sessions if s.status in (STATUS_CREATED, STATUS_ACTIVE, STATUS_PAUSED)
    )
    cancelled_count = sum(1 for s in sessions if s.status == STATUS_CANCELLED)
    active_session = next(
        (s for s in sessions if s.status in (STATUS_CREATED, STATUS_ACTIVE, STATUS_PAUSED)), None
    )
    latest_gap = (
        GapAnalysis.query.filter_by(user_id=current_user.id)
        .order_by(GapAnalysis.created_at.desc(), GapAnalysis.id.desc())
        .first()
    )

    return render_template(
        "dashboard/index.html", total=len(sessions), completed=len(completed),
        avg=avg, recent=recent, profile=profile, resume=resume, jd_count=jd_count,
        active_count=active_count, cancelled_count=cancelled_count,
        progress=progress, resume_ready=resume_ready, profile_pct=profile_pct,
        jd_ready=jd_ready, interview_ready=interview_ready, skill_count=skill_count,
        skill_bar=skill_bar, active_session=active_session, latest_gap=latest_gap,
        today=date.today().strftime("%A, %d %B"),
    )
