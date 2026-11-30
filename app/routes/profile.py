from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from app.extensions import db
from app.models.interview_recording import InterviewRecording
from app.models.profile import CandidateProfile

bp = Blueprint("profile", __name__, url_prefix="/profile")


def _current_profile() -> CandidateProfile:
    profile = CandidateProfile.query.filter_by(user_id=current_user.id).first()
    if profile is None:
        profile = CandidateProfile(user_id=current_user.id)
        db.session.add(profile)
        db.session.commit()
    return profile


@bp.route("/", methods=["GET"])
@login_required
def view():
    profile = _current_profile()
    # Candidate's private webcam interview recordings (owner-only; never
    # exposes filesystem paths — playback goes through authenticated routes).
    recordings = (
        InterviewRecording.query.filter_by(user_id=current_user.id)
        .order_by(InterviewRecording.created_at.desc(), InterviewRecording.id.desc())
        .all()
    )
    return render_template("profile/view.html", profile=profile, recordings=recordings)


@bp.route("/edit", methods=["GET", "POST"])
@login_required
def edit():
    profile = _current_profile()
    if request.method == "POST":
        profile.full_name = (request.form.get("full_name") or "").strip()
        profile.phone = (request.form.get("phone") or "").strip()
        profile.education = (request.form.get("education") or "").strip()
        try:
            profile.experience_years = float(request.form.get("experience_years") or 0)
        except ValueError:
            profile.experience_years = 0.0
        profile.experience_text = (request.form.get("experience_text") or "").strip()
        skills_raw = (request.form.get("skills") or "").strip()
        profile.skills = [s.strip() for s in skills_raw.split(",") if s.strip()]
        profile.projects = (request.form.get("projects") or "").strip()
        profile.certifications = (request.form.get("certifications") or "").strip()
        profile.preferred_role = (request.form.get("preferred_role") or "").strip()
        profile.industry = (request.form.get("industry") or "").strip()
        profile.seniority = (request.form.get("seniority") or "entry").strip()
        profile.preferred_language = (request.form.get("preferred_language") or "en").strip()
        db.session.commit()
        flash("Profile updated.", "success")
        return redirect(url_for("profile.view"))
    return render_template("profile/edit.html", profile=profile)
