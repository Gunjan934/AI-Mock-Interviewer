"""Knowledge base and RAG routes (Phase 6)."""
from __future__ import annotations

from flask import Blueprint, current_app, flash, jsonify, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from app.extensions import db
from app.models.knowledge import KnowledgeDocument
from app.rag.config import get_rag_config
from app.rag.rag_service import grounded_answer, retrieve_context
from app.services.knowledge_service import create_document, delete_document, process_document, search_knowledge

bp = Blueprint("knowledge", __name__, url_prefix="/knowledge")


@bp.route("/", methods=["GET"])
@login_required
def index():
    docs = KnowledgeDocument.query.filter_by(user_id=current_user.id).order_by(KnowledgeDocument.id.desc()).all()
    counts = {
        "total": len(docs),
        "completed": sum(1 for d in docs if d.processing_status == "COMPLETED"),
        "processing": sum(1 for d in docs if d.processing_status in {"PENDING", "PROCESSING"}),
        "failed": sum(1 for d in docs if d.processing_status == "FAILED"),
    }
    return render_template("knowledge/index.html", docs=docs, counts=counts, rag_enabled=bool(current_app.config.get("RAG_ENABLED", False)))


@bp.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "POST":
        file = request.files.get("file") or request.files.get("document")
        collection = (request.form.get("collection") or "default").strip()[:128] or "default"
        if not file or not getattr(file, "filename", ""):
            flash("Please select a file to upload.", "danger")
            return render_template("knowledge/upload.html")
        try:
            doc = create_document(current_user.id, file, collection=collection)
            # process synchronously for now (real ingestion); can fail safely
            try:
                process_document(doc.id, user_id=current_user.id, app=current_app)
                flash("Document uploaded and processed successfully.", "success")
            except Exception as e:
                flash(f"Document uploaded but processing failed: {e}", "danger")
            return redirect(url_for("knowledge.detail", doc_id=doc.id))
        except Exception as e:
            flash(f"Upload failed: {e}", "danger")
    return render_template("knowledge/upload.html")


@bp.route("/<int:doc_id>", methods=["GET"])
@login_required
def detail(doc_id: int):
    doc = KnowledgeDocument.query.filter_by(id=doc_id, user_id=current_user.id).first_or_404()
    return render_template("knowledge/detail.html", doc=doc, rag_enabled=bool(current_app.config.get("RAG_ENABLED", False)))


@bp.route("/<int:doc_id>/delete", methods=["POST"])
@login_required
def delete(doc_id: int):
    ok = delete_document(doc_id, current_user.id, app=current_app)
    flash("Document deleted." if ok else "Document not found.", "success" if ok else "danger")
    return redirect(url_for("knowledge.index"))


@bp.route("/<int:doc_id>/retry", methods=["POST"])
@login_required
def retry(doc_id: int):
    doc = KnowledgeDocument.query.filter_by(id=doc_id, user_id=current_user.id).first_or_404()
    try:
        process_document(doc.id, user_id=current_user.id, app=current_app)
        flash("Document reprocessed successfully.", "success")
    except Exception as e:
        flash(f"Reprocessing failed: {e}", "danger")
    return redirect(url_for("knowledge.detail", doc_id=doc.id))


@bp.route("/search", methods=["GET", "POST"])
@login_required
def search():
    query = (request.values.get("q") or request.values.get("query") or "").strip()
    results = None
    error = None
    if query:
        try:
            cfg = get_rag_config(current_app)
            results = search_knowledge(query, user_id=current_user.id, top_k=cfg.get("RAG_TOP_K", 5), app=current_app)
        except Exception as e:
            error = str(e)
    return render_template("knowledge/search.html", query=query, results=results, error=error, rag_enabled=bool(current_app.config.get("RAG_ENABLED", False)))


@bp.route("/api/search", methods=["POST"])
@login_required
def api_search():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"ok": False, "error": {"code": "bad_request", "message": "Query is required."}}), 400
    try:
        cfg = get_rag_config(current_app)
        res = search_knowledge(query, user_id=current_user.id, top_k=int(data.get("top_k") or cfg.get("RAG_TOP_K", 5)), app=current_app)
        return jsonify({"ok": True, **res})
    except Exception as e:
        return jsonify({"ok": False, "error": {"code": "retrieval_failed", "message": str(e)}}), 500


@bp.route("/playground", methods=["GET"])
@login_required
def playground():
    return render_template("knowledge/search.html", playground=True, query="", results=None, error=None, rag_enabled=bool(current_app.config.get("RAG_ENABLED", False)))


@bp.route("/api/generate", methods=["POST"])
@login_required
def api_generate():
    if not current_app.config.get("RAG_ENABLED", False):
        return jsonify({"ok": False, "error": {"code": "disabled", "message": "RAG is disabled. Enable RAG_ENABLED after verification."}}), 400
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"ok": False, "error": {"code": "bad_request", "message": "Query is required."}}), 400
    try:
        from app.ai.client import get_ai_service
        ai_service = get_ai_service(current_app._get_current_object())
        if not getattr(ai_service, "configured", False):
            return jsonify({"ok": False, "error": {"code": "not_configured", "message": "AI service is not configured."}}), 503
        payload = grounded_answer(query, user_id=current_user.id, ai_service=ai_service, app=current_app)
        return jsonify({"ok": True, **payload})
    except Exception as e:
        return jsonify({"ok": False, "error": {"code": "generation_failed", "message": str(e)}}), 500
