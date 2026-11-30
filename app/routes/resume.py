import os
import uuid

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from app.ai.exceptions import AIProviderError, AIValidationError
from app.extensions import db
from app.models.profile import CandidateProfile
from app.models.question import VALID_DIFFICULTY
from app.models.resume import PROVENANCE_DOC, PROVENANCE_USER, Resume, ResumeFact
from app.rag.job_recommendation_service import recommend_jobs
from app.services.resume_interview_service import (
    _DEFAULT_COUNT,
    _MAX_COUNT,
    _MIN_COUNT,
    RESUME_DIFFICULTY_MAP,
    RESUME_INTERVIEW_TYPES,
    ResumeInsufficientError,
    build_resume_facts_text,
    create_resume_interview_session,
)
from app.services.resume_service import checksum_bytes, extract_basic_facts, extract_text_from_pdf

bp = Blueprint("resume", __name__, url_prefix="/resume")


def _save_upload(file_storage):
    filename = secure_filename(file_storage.filename or "")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in current_app.config["ALLOWED_RESUME_EXTENSIONS"]:
        return None, "Only PDF resumes are accepted in this version."
    data = file_storage.read()
    if len(data) > current_app.config["MAX_CONTENT_LENGTH"]:
        return None, "File exceeds the 5 MB size limit."
    if not data.startswith(b"%PDF"):
        return None, "Uploaded file is not a valid PDF."
    stored = f"{uuid.uuid4().hex}.pdf"
    os.makedirs(current_app.config["UPLOAD_FOLDER"], exist_ok=True)
    path = os.path.join(current_app.config["UPLOAD_FOLDER"], stored)
    with open(path, "wb") as fh:
        fh.write(data)
    resume = Resume(
        user_id=current_user.id,
        filename=filename,
        stored_filename=stored,
        file_size=len(data),
        checksum=checksum_bytes(data),
        status="uploaded",
    )
    db.session.add(resume)
    db.session.commit()
    return resume, None


@bp.route("/", methods=["GET", "POST"])
@login_required
def index():
    if request.method == "POST":
        file = request.files.get("resume")
        if not file or not file.filename:
            flash("Choose a PDF file to upload.", "danger")
        else:
            resume, err = _save_upload(file)
            if err:
                flash(err, "danger")
            else:
                # Parse immediately (synchronous 60% scope)
                path = os.path.join(current_app.config["UPLOAD_FOLDER"], resume.stored_filename)
                try:
                    text = extract_text_from_pdf(path)
                    resume.raw_text = text[:20000]
                    resume.status = "parsed" if text else "failed"
                    facts = extract_basic_facts(text)
                    for key, value in facts.items():
                        db.session.add(ResumeFact(
                            resume_id=resume.id, field_key=key,
                            field_value=value, provenance=PROVENANCE_DOC,
                        ))
                    db.session.commit()
                    flash("Resume uploaded and parsed. Review the extracted information.", "success")
                except Exception:
                    resume.status = "failed"
                    db.session.commit()
                    flash("Upload saved but text extraction failed.", "warning")
                return redirect(url_for("resume.review", resume_id=resume.id))
    resumes = Resume.query.filter_by(user_id=current_user.id).order_by(Resume.id.desc()).all()
    return render_template("resume/index.html", resumes=resumes)


@bp.route("/<int:resume_id>/review", methods=["GET", "POST"])
@login_required
def review(resume_id: int):
    resume = Resume.query.filter_by(id=resume_id, user_id=current_user.id).first_or_404()
    if request.method == "POST":
        for fact in resume.facts:
            new_val = request.form.get(f"fact_{fact.field_key}", fact.field_value)
            if new_val != fact.field_value:
                fact.field_value = new_val
                fact.provenance = PROVENANCE_USER
            fact.confirmed = bool(request.form.get("confirm"))
        db.session.commit()
        flash("Resume information updated.", "success")
        return redirect(url_for("resume.index"))
    facts = {f.field_key: f for f in resume.facts}
    return render_template("resume/review.html", resume=resume, facts=facts)


@bp.route("/<int:resume_id>/recommend", methods=["GET"])
@login_required
def recommend(resume_id: int):
    """Run the resume → job recommendation RAG flow for this resume."""
    resume = Resume.query.filter_by(id=resume_id, user_id=current_user.id).first_or_404()
    try:
        result = recommend_jobs(user_id=current_user.id, resume_id=resume_id, app=current_app)
    except Exception as e:
        # Render a graceful error page (LLM errors, unexpected failures).
        result = {"ok": False, "error": f"Job recommendations failed: {e}",
                  "recommendations": [], "sources": []}
    return render_template("resume/recommendations.html", result=result, resume=resume)


@bp.route("/<int:resume_id>/delete", methods=["POST"])
@login_required
def delete(resume_id: int):
    resume = Resume.query.filter_by(id=resume_id, user_id=current_user.id).first_or_404()
    path = os.path.join(current_app.config["UPLOAD_FOLDER"], resume.stored_filename)
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass
    db.session.delete(resume)
    db.session.commit()
    flash("Resume deleted.", "info")
    return redirect(url_for("resume.index"))


@bp.route("/<int:resume_id>/interview/setup", methods=["GET", "POST"])
@login_required
def interview_setup(resume_id: int):
    """Resume-Based AI Mock Interview — start an AI interview grounded in the resume.

    GET renders the configuration form. POST validates inputs, generates
    resume-based questions via NVIDIA, creates an ``InterviewSession`` and
    redirects into the existing interview room (``/interview/<id>``).
    """
    resume = Resume.query.filter_by(id=resume_id, user_id=current_user.id).first_or_404()
    profile = CandidateProfile.query.filter_by(user_id=current_user.id).first()
    role = (profile.preferred_role if profile else "") or ""

    if request.method == "POST":
        interview_type = (request.form.get("interview_type") or "technical").strip().lower()
        difficulty_raw = (request.form.get("difficulty") or "standard").strip()
        difficulty = RESUME_DIFFICULTY_MAP.get(difficulty_raw) or "standard"
        try:
            count = int(request.form.get("num_questions") or "5")
        except (ValueError, TypeError):
            count = _DEFAULT_COUNT
        count = max(_MIN_COUNT, min(_MAX_COUNT, count))

        errors = []
        if interview_type not in RESUME_INTERVIEW_TYPES:
            errors.append("Select a valid interview type.")
        if difficulty not in VALID_DIFFICULTY:
            errors.append("Select a valid difficulty.")
        if errors:
            for msg in errors:
                flash(msg, "danger")
        else:
            try:
                session = create_resume_interview_session(
                    resume, count=count, difficulty=difficulty,
                    role=role, interview_type=interview_type,
                )
            except ResumeInsufficientError as exc:
                flash(str(exc), "danger")
            except AIProviderError as exc:
                db.session.rollback()
                flash(f"AI question generation is unavailable right now ({exc.code}).", "danger")
            except AIValidationError as exc:
                db.session.rollback()
                flash(str(exc) or "AI question generation failed validation.", "danger")
            except Exception:  # noqa: BLE001 - never crash the route on AI edge cases
                db.session.rollback()
                flash("Resume-based interview failed to start. Please try again.", "danger")
            else:
                flash("Questions generated from your resume. Begin your interview.", "success")
                # Same entry point as the existing AI interview setup:
                # /interview/<id>/start sets status=active and redirects to the room.
                return redirect(url_for("interview.start", session_id=session.id))

    summary = build_resume_facts_text(resume) or (resume.raw_text or "").strip()
    return render_template(
        "resume/interview_setup.html",
        resume=resume,
        resume_summary=summary[:300],
        interview_types=RESUME_INTERVIEW_TYPES,
        difficulties=[("beginner", "Beginner"), ("intermediate", "Intermediate"), ("advanced", "Advanced")],
    )
