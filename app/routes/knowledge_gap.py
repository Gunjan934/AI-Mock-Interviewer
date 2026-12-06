"""Interview Knowledge Gap Detector routes.

Thin, authenticated, CSRF-protected layer. All RAG/persistence logic lives in
``app.knowledge_gap.report_service``. Every analysis/document lookup is
ownership-scoped to ``current_user.id``.
"""
from __future__ import annotations

from pathlib import Path

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_login import current_user, login_required

from app.ai.client import get_ai_service
from app.extensions import db
from app.knowledge_gap.report_service import (
    AnalysisError,
    create_analysis,
    delete_analysis,
    get_analysis,
    get_document,
    list_analyses,
    report_data,
    rerun_analysis,
    toggle_topic,
)
from app.models.interview import STATUS_CREATED, InterviewSession, SessionQuestion
from app.models.knowledge_gap import GapPage, STATUS_STRONG
from app.models.question import VALID_ROLES
from app.services.interview_service import CandidateAIError, prepare_ai_first_question

bp = Blueprint("knowledge_gap", __name__, url_prefix="/knowledge-gap")


@bp.route("/", methods=["GET"])
@login_required
def index():
    analyses = list_analyses(current_user.id, limit=8)
    latest = analyses[0] if analyses else None
    return render_template(
        "knowledge_gap/index.html",
        analyses=analyses,
        latest=latest,
        max_supporting=int(current_app.config.get("KNOWLEDGE_GAP_MAX_SUPPORTING_FILES", 5)),
    )


@bp.route("/analyze", methods=["POST"])
@login_required
def analyze():
    supporting = request.files.getlist("supporting_documents")
    max_supporting = int(current_app.config.get("KNOWLEDGE_GAP_MAX_SUPPORTING_FILES", 5))
    if len([f for f in supporting if f and f.filename]) > max_supporting:
        flash(f"Upload at most {max_supporting} supporting documents.", "danger")
        return redirect(url_for("knowledge_gap.index"))
    try:
        analysis = create_analysis(
            current_user.id,
            resume_file=request.files.get("resume"),
            job_description_text=request.form.get("job_description") or "",
            supporting_files=supporting,
            job_title=(request.form.get("job_title") or "").strip(),
            ai_service=get_ai_service(current_app._get_current_object()),
            use_ai=_use_ai(request),
            app=current_app,
        )
    except AnalysisError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("knowledge_gap.index"))
    flash("Analysis complete. Review your knowledge gap report below.", "success")
    return redirect(url_for("knowledge_gap.report", analysis_id=analysis.id))


@bp.route("/history", methods=["GET"])
@login_required
def history():
    return render_template("knowledge_gap/history.html", analyses=list_analyses(current_user.id))


@bp.route("/<int:analysis_id>", methods=["GET"])
@login_required
def report(analysis_id: int):
    analysis = get_analysis(analysis_id, current_user.id)
    if analysis is None:
        abort(404)
    data = report_data(analysis)
    return render_template("knowledge_gap/report.html", **data)


@bp.route("/<int:analysis_id>/rerun", methods=["POST"])
@login_required
def rerun(analysis_id: int):
    try:
        analysis = rerun_analysis(
            analysis_id,
            current_user.id,
            resume_file=request.files.get("resume"),
            job_description_text=(request.form.get("job_description") or "").strip() or None,
            supporting_files=request.files.getlist("supporting_documents"),
            ai_service=get_ai_service(current_app._get_current_object()),
            use_ai=_use_ai(request),
            app=current_app,
        )
    except AnalysisError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("knowledge_gap.report", analysis_id=analysis_id))
    flash("Analysis re-run complete. The previous report is still available in history.", "success")
    return redirect(url_for("knowledge_gap.report", analysis_id=analysis.id))


@bp.route("/<int:analysis_id>/delete", methods=["POST"])
@login_required
def delete(analysis_id: int):
    if delete_analysis(analysis_id, current_user.id, app=current_app):
        flash("Analysis deleted.", "info")
    else:
        flash("Analysis not found.", "danger")
    return redirect(url_for("knowledge_gap.history"))


@bp.route("/topics/<int:topic_id>/toggle", methods=["POST"])
@login_required
def toggle_topic_route(topic_id: int):
    topic = toggle_topic(topic_id, current_user.id)
    if topic is None:
        abort(404)
    return redirect(url_for("knowledge_gap.report", analysis_id=topic.analysis_id))


@bp.route("/<int:analysis_id>/practice", methods=["POST"])
@login_required
def practice(analysis_id: int):
    """Start an AI practice interview focused on this report's weak areas.

    Reuses the existing interview engine (``InterviewSession`` +
    ``prepare_ai_first_question``); no second interview system is created.
    """
    analysis = get_analysis(analysis_id, current_user.id)
    if analysis is None:
        abort(404)
    weak = [s.skill for s in analysis.skills.all() if s.status != STATUS_STRONG][:6]
    if not weak:
        flash("No weak areas were identified in this report - nothing to focus on.", "info")
        return redirect(url_for("knowledge_gap.report", analysis_id=analysis.id))
    ai_service = get_ai_service(current_app._get_current_object())
    if not getattr(ai_service, "configured", False):
        flash("AI practice interviews are not configured right now. You can still use the question bank.", "warning")
        return redirect(url_for("knowledge_gap.report", analysis_id=analysis.id))

    role = _role_for(analysis.target_role)
    session = InterviewSession(
        user_id=current_user.id,
        role=role,
        category="technical",
        difficulty="standard",
        num_questions=5,
        status=STATUS_CREATED,
        ai_mode=True,
        ai_interview_type="general",
        topic=("Focus areas: " + ", ".join(weak))[:128],
    )
    db.session.add(session)
    db.session.flush()
    try:
        specs = prepare_ai_first_question(session, ai_service)
    except CandidateAIError as exc:
        db.session.rollback()
        flash(f"Could not start the practice interview: {exc.message}", "danger")
        return redirect(url_for("knowledge_gap.report", analysis_id=analysis.id))
    except Exception:  # noqa: BLE001 - never crash the report page
        db.session.rollback()
        flash("Could not start the practice interview. Please try the standard setup.", "danger")
        return redirect(url_for("knowledge_gap.report", analysis_id=analysis.id))
    for i, spec in enumerate(specs):
        db.session.add(SessionQuestion(
            session_id=session.id,
            sequence=i,
            question_text=spec["question_text"],
            keywords=spec.get("keywords") or [],
            source=spec.get("source", SessionQuestion.SOURCE_AI),
            ai_metadata=spec.get("ai_metadata"),
        ))
    db.session.commit()
    flash("Practice interview created from your weakest areas.", "success")
    return redirect(url_for("interview.start", session_id=session.id))


@bp.route("/documents/<int:document_id>/page/<int:page_number>", methods=["GET"])
@login_required
def document_page(document_id: int, page_number: int):
    doc = get_document(document_id, current_user.id)
    if doc is None:
        abort(404)
    page = GapPage.query.filter_by(
        document_id=doc.id, user_id=current_user.id, page_number=int(page_number)
    ).first_or_404()
    total = doc.total_pages or GapPage.query.filter_by(document_id=doc.id).count() or 1
    return render_template(
        "knowledge_gap/page.html", doc=doc, page=page, page_number=page_number, total_pages=total,
    )


@bp.route("/documents/<int:document_id>/file", methods=["GET"])
@login_required
def document_file(document_id: int):
    doc = get_document(document_id, current_user.id)
    if doc is None or not doc.filename:
        abort(404)
    root = (current_app.config.get("KNOWLEDGE_GAP_UPLOAD_FOLDER") or "").strip()
    if not root:
        abort(404)
    root_path = Path(root).resolve()
    path = (root_path / str(doc.analysis_id) / doc.filename).resolve()
    if root_path not in path.parents or not path.exists() or not path.is_file():
        abort(404)
    mimetype = doc.mime_type or ("application/pdf" if doc.file_type == "pdf" else "application/octet-stream")
    resp = send_file(
        str(path), mimetype=mimetype, as_attachment=False,
        download_name=doc.original_filename or doc.filename, max_age=0,
    )
    resp.headers["Cache-Control"] = "no-store, private"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


def _use_ai(request) -> bool:
    """AI refinement checkbox (hidden 0 + checkbox 1); defaults to on."""
    return (request.form.get("use_ai") or "1").strip() == "1"


def _role_for(target_role: str) -> str:
    role = (target_role or "").strip()
    for known in VALID_ROLES:
        if known.lower() in role.lower():
            return known
    return role[:128] or "Software Engineer"
