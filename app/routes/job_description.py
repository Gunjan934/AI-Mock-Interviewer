from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from app.extensions import db
from app.models.job_description import (
    MATCH_EVIDENCED,
    MATCH_NOT,
    MATCH_PARTIAL,
    MATCH_UNCLEAR,
    JobDescription,
    JobRequirement,
)
from app.models.profile import CandidateProfile
from app.models.resume import Resume
from app.rag.job_ingestion import index_all_jobs, index_job_description
from app.services.jd_service import (
    compare_with_profile,
    extract_benefits,
    extract_employment_type,
    extract_location,
    extract_requirements,
    match_percentage,
)

bp = Blueprint("jd", __name__, url_prefix="/jd")


def _latest_resume_skills() -> str:
    resume = Resume.query.filter_by(user_id=current_user.id).order_by(Resume.id.desc()).first()
    if not resume:
        return ""
    for fact in resume.facts:
        if fact.field_key == "skills":
            return fact.field_value or ""
    return ""


@bp.route("/", methods=["GET", "POST"])
@login_required
def index():
    if request.method == "POST":
        title = (request.form.get("title") or "").strip()[:255]
        raw = (request.form.get("raw_text") or "").strip()
        if len(raw) < 50:
            flash("Paste a job description of at least 50 characters.", "danger")
        else:
            jd = JobDescription(user_id=current_user.id, title=title, raw_text=raw)
            db.session.add(jd)
            db.session.flush()
            for r in extract_requirements(raw):
                db.session.add(JobRequirement(
                    job_description_id=jd.id, text=r["text"], kind=r["kind"]
                ))
            db.session.commit()
            _refresh_match(jd)
            flash("Job description saved and analysed.", "success")
            return redirect(url_for("jd.match", jd_id=jd.id))
    jds = JobDescription.query.filter_by(user_id=current_user.id).order_by(JobDescription.id.desc()).all()
    return render_template(
        "job_description/index.html",
        jds=jds,
        jobs_panel=[_job_panel(jd) for jd in jds],
    )


@bp.route("/<int:jd_id>", methods=["GET", "POST"])
@login_required
def detail(jd_id: int):
    jd = JobDescription.query.filter_by(id=jd_id, user_id=current_user.id).first_or_404()
    if request.method == "POST":
        jd.title = (request.form.get("title") or "").strip()[:255]
        jd.raw_text = (request.form.get("raw_text") or "").strip()
        JobRequirement.query.filter_by(job_description_id=jd.id).delete()
        for r in extract_requirements(jd.raw_text):
            db.session.add(JobRequirement(
                job_description_id=jd.id, text=r["text"], kind=r["kind"]
            ))
        db.session.commit()
        _refresh_match(jd)
        flash("Job description updated.", "success")
        return redirect(url_for("jd.match", jd_id=jd.id))
    return render_template("job_description/detail.html", jd=jd)


@bp.route("/<int:jd_id>/match", methods=["GET"])
@login_required
def match(jd_id: int):
    jd = JobDescription.query.filter_by(id=jd_id, user_id=current_user.id).first_or_404()
    compared = _refresh_match(jd)
    pct = match_percentage(compared)
    matched = [c for c in compared if c["match_status"] == "evidenced"]
    missing = [c for c in compared if c["match_status"] == "not_evidenced"]
    return render_template(
        "job_description/match.html", jd=jd, compared=compared, pct=pct,
        matched=matched, missing=missing,
    )


@bp.route("/<int:jd_id>/index", methods=["POST"])
@login_required
def index_job(jd_id: int):
    """Index one job description into the job vector store (used by recommendation retrieval)."""
    jd = JobDescription.query.filter_by(id=jd_id, user_id=current_user.id).first_or_404()
    try:
        index_job_description(jd, app=current_app)
        flash(f"Indexed job '{jd.title or f'#{jd.id}'}' to the job index.", "success")
    except Exception as e:
        flash(f"Job indexing failed: {e}", "danger")
    return redirect(url_for("jd.detail", jd_id=jd.id))


@bp.route("/index-all", methods=["POST"])
@login_required
def index_all():
    """Index all of the current user's saved job descriptions into the job store."""
    try:
        result = index_all_jobs(app=current_app)
        flash(f"Indexed {result['indexed']} job description(s) to the job index.", "success")
    except Exception as e:
        flash(f"Job indexing failed: {e}", "danger")
    return redirect(url_for("jd.index"))


def _job_panel(jd: JobDescription) -> dict:
    """Read-only presentation data for the Job Details drawer.

    Maps ONLY real JobDescription / JobRequirement fields. Structured values
    not stored in the database are conservatively read from the saved
    raw_text by app.services.jd_service; nothing is invented.
    """
    raw = jd.raw_text or ""
    requirements = [
        {
            "text": r.text or "",
            "kind": r.kind or "skill",
            "match_status": r.match_status or MATCH_UNCLEAR,
            "evidence": r.evidence or "",
        }
        for r in jd.requirements
    ]
    skills = [r["text"] for r in requirements if r["kind"] == "skill" and r["text"]]
    core_requirements = [r for r in requirements if r["kind"] != "skill" and r["text"]]
    match_counts = {
        MATCH_EVIDENCED: sum(1 for r in requirements if r["match_status"] == MATCH_EVIDENCED),
        MATCH_PARTIAL: sum(1 for r in requirements if r["match_status"] == MATCH_PARTIAL),
        MATCH_NOT: sum(1 for r in requirements if r["match_status"] == MATCH_NOT),
        MATCH_UNCLEAR: sum(1 for r in requirements if r["match_status"] == MATCH_UNCLEAR),
    }
    created = jd.created_at
    updated = jd.updated_at
    return {
        "id": jd.id,
        "title": jd.title or "Untitled role",
        "location": extract_location(raw),
        "employment_type": extract_employment_type(raw),
        "description": raw,
        "requirements": core_requirements,
        "skills": skills,
        "benefits": extract_benefits(raw),
        "requirements_count": len(requirements),
        "match_counts": match_counts,
        "created": created.strftime("%b %d, %Y") if created else "",
        "updated": updated.strftime("%b %d, %Y") if updated else "",
        "edit_url": url_for("jd.detail", jd_id=jd.id),
        "match_url": url_for("jd.match", jd_id=jd.id),
        "share_url": url_for("jd.detail", jd_id=jd.id, _external=True),
    }


def _refresh_match(jd: JobDescription):
    profile = CandidateProfile.query.filter_by(user_id=current_user.id).first()
    skills = profile.skills if profile else []
    compared = compare_with_profile(
        [{"text": r.text, "kind": r.kind} for r in jd.requirements],
        skills, _latest_resume_skills(),
    )
    for req, c in zip(jd.requirements, compared):
        req.match_status = c["match_status"]
        req.evidence = c["evidence"]
    db.session.commit()
    return compared
