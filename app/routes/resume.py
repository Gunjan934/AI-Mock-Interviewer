import os
import uuid

from flask import Blueprint, current_app, flash, jsonify, redirect, render_template, request, send_file, url_for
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
from app.services.resume_service import (
    checksum_bytes,
    extract_basic_facts,
    extract_text_from_pdf,
    is_insufficient_text,
)

bp = Blueprint("resume", __name__, url_prefix="/resume")


def _truncate_utf8(text: str, max_bytes: int) -> str:
    """Truncate to at most max_bytes UTF-8 bytes without splitting a character."""
    data = (text or "").encode("utf-8")
    if len(data) <= max_bytes:
        return text or ""
    return data[:max_bytes].decode("utf-8", "ignore")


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
                    # Store raw text with a safe UTF-8 byte cap (MySQL TEXT limit);
                    # skill extraction uses the FULL text above, nothing is dropped.
                    resume.raw_text = _truncate_utf8(text, 60000)
                    insufficient = is_insufficient_text(text)
                    resume.status = "parsed" if text else "failed"
                    # Always run extraction on the FULL extracted text (not truncated).
                    facts = extract_basic_facts(text)
                    for key, value in facts.items():
                        db.session.add(ResumeFact(
                            resume_id=resume.id, field_key=key,
                            field_value=value, provenance=PROVENANCE_DOC,
                        ))
                    db.session.commit()
                    if insufficient:
                        # Scanned / image-only or near-empty PDF: say so plainly.
                        flash(
                            "Resume uploaded, but very little text could be extracted from the PDF. "
                            "If it is a scanned or image-based document, OCR may be required. "
                            "Review the extracted information carefully.",
                            "warning",
                        )
                    else:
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


@bp.route("/<int:resume_id>/file", methods=["GET"])
@login_required
def file(resume_id: int):
    """Serve the original uploaded PDF privately (authenticated + owned).

    Not a public static URL; path is server-generated + verified to stay under
    UPLOAD_FOLDER. Used by the in-page PDF preview and downloads.
    """
    resume = Resume.query.filter_by(id=resume_id, user_id=current_user.id).first_or_404()
    stored = resume.stored_filename or ""
    upload_root = os.path.abspath(current_app.config["UPLOAD_FOLDER"])
    path = os.path.abspath(os.path.join(upload_root, stored))
    # prevent traversal; only serve inside the upload root
    if not (path == upload_root or path.startswith(upload_root + os.sep)):
        from flask import abort
        abort(404)
    if not stored or not os.path.exists(path):
        from flask import abort
        abort(404)
    return send_file(
        path,
        mimetype="application/pdf",
        as_attachment=False,
        download_name=resume.filename or "resume.pdf",
    )


@bp.route("/<int:resume_id>/rename", methods=["POST"])
@login_required
def rename(resume_id: int):
    """Rename a resume's display filename only (not the stored PDF)."""
    resume = Resume.query.filter_by(id=resume_id, user_id=current_user.id).first_or_404()
    data = request.get_json(silent=True) or {}
    new_name = (data.get("filename") if request.is_json else request.form.get("filename"))
    new_name = (new_name or "").strip()
    if not new_name:
        if request.is_json:
            return jsonify({"ok": False, "error": "Please enter a name."}), 400
        flash("Please enter a name.", "danger")
        return redirect(url_for("resume.index"))
    # keep a .pdf suffix; rename display name only, NOT stored_filename
    if not new_name.lower().endswith(".pdf"):
        new_name = new_name + ".pdf"
    resume.filename = new_name[:255]
    db.session.commit()
    if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" or \
       (request.accept_mimetypes.best or "") == "application/json":
        return jsonify({"ok": True, "filename": resume.filename})
    flash("Resume renamed.", "success")
    return redirect(url_for("resume.index"))


@bp.route("/<int:resume_id>/delete", methods=["POST"])
@login_required
def delete(resume_id: int):
    """Delete a resume + its facts; remove its private file if not shared."""
    resume = Resume.query.filter_by(id=resume_id, user_id=current_user.id).first_or_404()
    stored = resume.stored_filename or ""
    upload_root = os.path.abspath(current_app.config["UPLOAD_FOLDER"])
    path = os.path.abspath(os.path.join(upload_root, stored)) if stored else ""
    name = resume.filename

    # Is this stored file referenced by any OTHER resume record? Don't delete shared files.
    shared = bool(stored) and Resume.query.filter(
        Resume.stored_filename == stored, Resume.id != resume.id
    ).count() > 0

    # ResumeFact rows removed via cascade; only this record is deleted.
    db.session.delete(resume)
    db.session.commit()

    if not shared and path and (path == upload_root or path.startswith(upload_root + os.sep)):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass

    if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" or \
       (request.accept_mimetypes.best or "") == "application/json":
        return jsonify({"ok": True, "deleted": resume_id})
    flash(f"Resume deleted.", "info")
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
