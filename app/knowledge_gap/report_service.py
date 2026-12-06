"""Orchestration and persistence for the Knowledge Gap Detector.

One analysis runs the complete RAG pipeline:

```
uploaded resume / supporting docs + pasted job description
  -> extraction (page/section provenance)
  -> NLP preprocessing + section-aware chunking
  -> embeddings -> Chroma (user_id + analysis_id metadata)
  -> dynamic job-requirement extraction
  -> hybrid evidence retrieval per requirement
  -> evidence-based skill classification + readiness score
  -> personalized roadmap + targeted interview questions
  -> persisted report
```

All rows and vector entries are scoped to the authenticated candidate. A
failed analysis is stored with ``status=FAILED`` and a safe error message so
the candidate can retry without losing the previous report.
"""
from __future__ import annotations

import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from flask import current_app
from werkzeug.utils import secure_filename

from app.extensions import db
from app.knowledge_gap.chunking import chunk_units
from app.knowledge_gap.evidence_retriever import retrieve_for_requirements
from app.knowledge_gap.extraction import extract_file, extract_text
from app.knowledge_gap.gap_analyzer import (
    assess_skills,
    priority_learning_areas,
    readiness_score,
    status_counts,
)
from app.knowledge_gap.ingestion import (
    delete_analysis_vectors,
    index_chunks,
    load_analysis_chunks,
)
from app.knowledge_gap.llm import get_ai_service, make_gap_ai
from app.knowledge_gap.requirement_analyzer import analyze_requirements
from app.knowledge_gap.roadmap_generator import generate_roadmap
from app.models.knowledge_gap import (
    ANALYSIS_COMPLETED,
    ANALYSIS_FAILED,
    ANALYSIS_PENDING,
    ANALYSIS_PROCESSING,
    DOC_JOB_DESCRIPTION,
    DOC_RESUME,
    DOC_SUPPORTING,
    IMPORTANCE_REQUIRED,
    STATUS_NEEDS_VERIFICATION,
    STATUS_NOT_DEMONSTRATED,
    STATUS_STRONG,
    GapAnalysis,
    GapDocument,
    GapEvidence,
    GapLearningTopic,
    GapPage,
    GapQuestion,
    GapSkill,
    STATUS_LABELS,
)
from app.models.resume import Resume
from app.rag.config import get_rag_config
from app.rag.exceptions import DocumentIngestionError


logger = logging.getLogger(__name__)

RESUME_EXTENSIONS = {"pdf", "docx"}
SUPPORTING_EXTENSIONS = {"pdf", "docx", "txt", "md", "markdown"}
MIN_JOB_DESCRIPTION_CHARS = 50


class AnalysisError(ValueError):
    """User-facing analysis failure (safe message, no internals)."""


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------
def get_analysis(analysis_id: int, user_id: int) -> GapAnalysis | None:
    return GapAnalysis.query.filter_by(id=int(analysis_id), user_id=int(user_id)).first()


def get_document(document_id: int, user_id: int) -> GapDocument | None:
    return GapDocument.query.filter_by(id=int(document_id), user_id=int(user_id)).first()


def list_analyses(user_id: int, limit: int | None = None) -> list[GapAnalysis]:
    query = GapAnalysis.query.filter_by(user_id=int(user_id)).order_by(GapAnalysis.id.desc())
    if limit:
        query = query.limit(int(limit))
    return query.all()


# ---------------------------------------------------------------------------
# Creation / rerun / deletion
# ---------------------------------------------------------------------------
def create_analysis(
    user_id: int,
    *,
    resume_file,
    job_description_text: str,
    supporting_files: list | None = None,
    job_title: str = "",
    ai_service=None,
    use_ai: bool = True,
    app=None,
) -> GapAnalysis:
    """Validate inputs, persist the analysis and run the RAG pipeline.

    ``use_ai=False`` skips all LLM refinement (fast deterministic report).
    """
    app = app or current_app
    jd_text = (job_description_text or "").strip()
    if len(jd_text) < MIN_JOB_DESCRIPTION_CHARS:
        raise AnalysisError(f"Paste a job description of at least {MIN_JOB_DESCRIPTION_CHARS} characters.")
    if resume_file is None or not getattr(resume_file, "filename", ""):
        raise AnalysisError("Upload your resume (PDF or DOCX) to analyse your skills.")

    analysis = GapAnalysis(
        user_id=int(user_id),
        title=(job_title or "").strip()[:255],
        target_role=(job_title or "").strip()[:255],
        job_description_text=jd_text,
        status=ANALYSIS_PENDING,
        summary="",
        error_message="",
    )
    db.session.add(analysis)
    db.session.flush()

    try:
        _store_file(analysis, resume_file, DOC_RESUME, app)
        _store_job_description(analysis)
        for file_storage in supporting_files or []:
            if file_storage is not None and getattr(file_storage, "filename", ""):
                _store_file(analysis, file_storage, DOC_SUPPORTING, app)
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        try:
            shutil.rmtree(_analysis_dir(analysis.id, app), ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass
        raise AnalysisError(str(exc)) from exc

    return run_analysis(analysis.id, user_id=user_id, ai_service=ai_service, use_ai=use_ai, app=app)


def rerun_analysis(
    analysis_id: int,
    user_id: int,
    *,
    resume_file=None,
    job_description_text: str | None = None,
    supporting_files: list | None = None,
    ai_service=None,
    use_ai: bool = True,
    app=None,
) -> GapAnalysis:
    """Create a fresh analysis from an existing one (optionally new resume/JD)."""
    app = app or current_app
    previous = get_analysis(analysis_id, user_id)
    if previous is None:
        raise AnalysisError("Analysis not found.")
    jd_text = (job_description_text or "").strip() or previous.job_description_text
    if len(jd_text) < MIN_JOB_DESCRIPTION_CHARS:
        raise AnalysisError(f"Paste a job description of at least {MIN_JOB_DESCRIPTION_CHARS} characters.")

    analysis = GapAnalysis(
        user_id=int(user_id),
        title=previous.title,
        target_role=previous.target_role,
        job_description_text=jd_text,
        status=ANALYSIS_PENDING,
    )
    db.session.add(analysis)
    db.session.flush()
    try:
        dest_dir = _analysis_dir(analysis.id, app)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for doc in previous.documents.all():
            if doc.document_type == DOC_JOB_DESCRIPTION:
                continue
            if doc.document_type == DOC_RESUME and resume_file is not None and getattr(resume_file, "filename", ""):
                continue
            src = _analysis_dir(previous.id, app) / doc.filename
            if not src.exists():
                continue
            new_name = f"{uuid4().hex}_{doc.original_filename}"
            shutil.copyfile(src, dest_dir / new_name)
            db.session.add(GapDocument(
                analysis_id=analysis.id, user_id=user_id, filename=new_name,
                original_filename=doc.original_filename, file_type=doc.file_type,
                mime_type=doc.mime_type, file_size=doc.file_size,
                document_type=doc.document_type, processing_status=ANALYSIS_PENDING,
            ))
        if resume_file is not None and getattr(resume_file, "filename", ""):
            _store_file(analysis, resume_file, DOC_RESUME, app)
        for file_storage in supporting_files or []:
            if file_storage is not None and getattr(file_storage, "filename", ""):
                _store_file(analysis, file_storage, DOC_SUPPORTING, app)
        _store_job_description(analysis)
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        raise AnalysisError(str(exc)) from exc
    return run_analysis(analysis.id, user_id=user_id, ai_service=ai_service, use_ai=use_ai, app=app)


def delete_analysis(analysis_id: int, user_id: int, app=None) -> bool:
    app = app or current_app
    analysis = get_analysis(analysis_id, user_id)
    if analysis is None:
        return False
    delete_analysis_vectors(analysis.id, user_id, app=app)
    try:
        folder = _analysis_dir(analysis.id, app)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to delete gap files analysis=%s: %s", analysis.id, exc)
    db.session.delete(analysis)
    db.session.commit()
    return True


def toggle_topic(topic_id: int, user_id: int) -> GapLearningTopic | None:
    topic = GapLearningTopic.query.filter_by(id=int(topic_id), user_id=int(user_id)).first()
    if topic is None:
        return None
    topic.completed = not bool(topic.completed)
    topic.completed_at = datetime.now(timezone.utc) if topic.completed else None
    db.session.commit()
    return topic


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_analysis(analysis_id: int, *, user_id: int, ai_service=None, use_ai: bool = True,
                 app=None) -> GapAnalysis:
    app = app or current_app
    analysis = get_analysis(analysis_id, user_id)
    if analysis is None:
        raise AnalysisError("Analysis not found.")
    analysis.status = ANALYSIS_PROCESSING
    analysis.error_message = ""
    db.session.commit()

    try:
        _run_pipeline(analysis, ai_service=ai_service, use_ai=use_ai, app=app)
    except Exception as exc:  # noqa: BLE001 - persist a safe failure state
        logger.exception("Knowledge gap analysis failed id=%s", analysis.id)
        db.session.rollback()
        analysis = get_analysis(analysis_id, user_id)
        if analysis is not None:
            analysis.status = ANALYSIS_FAILED
            analysis.error_message = _safe_error(exc)
            db.session.commit()
        delete_analysis_vectors(analysis_id, user_id, app=app)
        if isinstance(exc, AnalysisError):
            raise
        raise AnalysisError(analysis.error_message or "The analysis failed. Please try again.") from exc
    return analysis


def _run_pipeline(analysis: GapAnalysis, *, ai_service, use_ai: bool = True, app) -> None:
    cfg = get_rag_config(app)
    gap_ai = make_gap_ai(app, ai_service) if use_ai else None
    collection = f"gap_analysis_{analysis.id}"
    documents = analysis.documents.order_by(GapDocument.id).all()
    if not documents:
        raise AnalysisError("No documents were uploaded.")
    if not any(d.document_type == DOC_RESUME for d in documents):
        raise AnalysisError("A resume is required for the analysis.")

    # Requirement extraction only needs the job description, so it runs in
    # parallel with local document extraction/indexing. The thread touches no
    # database rows and is bounded by the GapAI time budget.
    max_reqs = int(app.config.get("KNOWLEDGE_GAP_MAX_REQUIREMENTS", 30))
    executor = ThreadPoolExecutor(max_workers=1)
    req_future = executor.submit(
        analyze_requirements,
        analysis.job_description_text,
        role_title=analysis.target_role,
        ai_service=gap_ai,
        max_requirements=max_reqs,
    )

    all_chunks = []
    try:
        _extract_and_index(analysis, documents, cfg, collection, all_chunks, app)
    except Exception:
        executor.shutdown(wait=False)
        raise

    # Requirements were extracted in parallel with the local work above.
    role_title, requirements = req_future.result()
    executor.shutdown(wait=False)
    if not requirements:
        raise AnalysisError(
            "No measurable requirements could be extracted from this job description. "
            "Add the responsibilities/skills sections and try again."
        )
    analysis.target_role = (role_title or analysis.target_role or "")[:255]
    analysis.title = (analysis.target_role or "Target role")[:255]

    # Hybrid evidence retrieval (semantic + keyword), scoped to this analysis
    # and to the candidate's documents only (the JD is not evidence).
    document_ids = [d.id for d in documents if d.document_type != DOC_JOB_DESCRIPTION]
    chunks = load_analysis_chunks(analysis.id, analysis.user_id, app=app)
    evidence_map = retrieve_for_requirements(
        requirements,
        user_id=analysis.user_id,
        analysis_id=analysis.id,
        collection=collection,
        document_ids=document_ids,
        all_chunks=chunks,
        top_k=int(app.config.get("KNOWLEDGE_GAP_TOP_K", 6)),
        similarity_threshold=float(app.config.get("KNOWLEDGE_GAP_EVIDENCE_THRESHOLD", 0.15)),
        app=app,
    )

    # Classification + score.
    assessments = assess_skills(
        requirements, evidence_map, ai_service=gap_ai,
        role_title=analysis.target_role, jd_text=analysis.job_description_text,
    )
    score = readiness_score(assessments)
    counts = status_counts(assessments)

    # Personalized roadmap + targeted questions.
    topics, questions = generate_roadmap(
        assessments, ai_service=gap_ai,
        role_title=analysis.target_role, jd_text=analysis.job_description_text,
    )
    # Persist the report.
    skill_rows: dict[str, GapSkill] = {}
    for assessment in assessments:
        row = GapSkill(
            analysis_id=analysis.id,
            user_id=analysis.user_id,
            skill=assessment.skill[:255],
            category=assessment.requirement.category,
            importance=assessment.requirement.importance,
            kind=assessment.requirement.kind,
            status=assessment.status,
            score=float(assessment.score),
            evidence_count=len(assessment.evidence),
            evidence_summary=assessment.evidence_summary[:6000],
            gap_reason=assessment.gap_reason[:4000],
            why_it_matters=assessment.why_it_matters[:4000],
            learn_recommendation=assessment.learn_recommendation[:4000],
        )
        db.session.add(row)
        db.session.flush()
        skill_rows[assessment.requirement.key()] = row
        for hit in assessment.evidence[:3]:
            db.session.add(GapEvidence(
                skill_id=row.id,
                document_id=hit.document_id,
                user_id=analysis.user_id,
                page_number=hit.page_number,
                section=(hit.section or None),
                excerpt=hit.text[:6000],
                similarity=float(hit.similarity),
                match_type=hit.match_type,
                document_name=hit.document_name[:255],
                document_type=hit.document_type,
            ))

    for index, topic in enumerate(topics):
        db.session.add(GapLearningTopic(
            analysis_id=analysis.id,
            user_id=analysis.user_id,
            skill_id=(skill_rows.get(topic.skill_key).id if skill_rows.get(topic.skill_key) else None),
            order_index=index,
            priority=topic.priority,
            topic=topic.topic[:255],
            why_it_matters=topic.why_it_matters[:4000],
            concepts=topic.concepts,
            exercise=topic.exercise[:4000],
            expected_outcome=topic.expected_outcome[:4000],
            related_questions=topic.related_questions,
        ))

    for question in questions:
        row = skill_rows.get(_norm_key(question.skill))
        db.session.add(GapQuestion(
            analysis_id=analysis.id,
            user_id=analysis.user_id,
            skill_id=(row.id if row else None),
            skill=question.skill[:255],
            question=question.question,
            difficulty=question.difficulty[:32],
            rationale=question.rationale[:2000],
            source=question.source,
        ))

    analysis.readiness_score = score
    analysis.requirement_count = len(assessments)
    analysis.strong_count = counts.get("strong", 0)
    analysis.partial_count = counts.get("partial", 0)
    analysis.needs_verification_count = counts.get("needs_verification", 0)
    analysis.not_demonstrated_count = counts.get("not_demonstrated", 0)
    analysis.summary = _summary(assessments, score, counts)
    analysis.status = ANALYSIS_COMPLETED
    analysis.completed_at = datetime.now(timezone.utc)
    db.session.commit()


def _extract_and_index(analysis, documents, cfg, collection, all_chunks, app) -> None:
    """Extract, chunk and embed the candidate documents into the vector store."""
    for doc in documents:
        try:
            units = _extract_units(doc, analysis, app)
            GapPage.query.filter_by(document_id=doc.id).delete(synchronize_session=False)
            for unit in units:
                db.session.add(GapPage(
                    document_id=doc.id, user_id=analysis.user_id,
                    page_number=int(unit.page_number), section=(unit.section or None),
                    original_text=unit.text, extraction_status="EXTRACTED",
                ))
            # The job description is the REQUIREMENT source, never candidate
            # evidence: indexing it would make every requirement look
            # "demonstrated" by the JD itself. Only candidate documents are
            # embedded and retrieved.
            chunks = []
            if doc.document_type != DOC_JOB_DESCRIPTION:
                chunks = chunk_units(
                    units,
                    document_id=doc.id,
                    document_name=doc.original_filename,
                    document_type=doc.document_type,
                    user_id=analysis.user_id,
                    analysis_id=analysis.id,
                    collection=collection,
                    chunk_size=int(cfg.get("RAG_CHUNK_SIZE", 800)),
                    chunk_overlap=int(cfg.get("RAG_CHUNK_OVERLAP", 150)),
                )
            doc.total_pages = len(units)
            doc.total_chunks = len(chunks)
            doc.processing_status = ANALYSIS_COMPLETED
            doc.error_message = ""
            all_chunks.extend(chunks)
        except DocumentIngestionError as exc:
            doc.processing_status = ANALYSIS_FAILED
            doc.error_message = str(exc)[:2000]
            if doc.document_type == DOC_RESUME:
                raise AnalysisError(f"Could not read your resume: {exc}") from exc
            logger.warning("Supporting document %s could not be read: %s", doc.id, exc)
        db.session.flush()

    if not all_chunks:
        raise AnalysisError(
            "No extractable text was found in the uploaded documents. "
            "If your resume is a scanned PDF, OCR is required."
        )
    # Embeddings + vector index (RAG is central: no keyword-only fallback).
    indexed = index_chunks(all_chunks, analysis_id=analysis.id, user_id=analysis.user_id, app=app)
    if indexed == 0:
        raise AnalysisError("The documents could not be indexed for retrieval.")


# ---------------------------------------------------------------------------
# File handling
# ---------------------------------------------------------------------------
def _analysis_dir(analysis_id: int, app) -> Path:
    root = Path(app.config.get("KNOWLEDGE_GAP_UPLOAD_FOLDER") or (Path(app.config["UPLOAD_FOLDER"]) / "knowledge_gap"))
    path = root / str(int(analysis_id))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _store_file(analysis: GapAnalysis, file_storage, document_type: str, app) -> GapDocument:
    filename = secure_filename(getattr(file_storage, "filename", "") or "")
    if not filename:
        raise AnalysisError("One of the uploaded files has no name.")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "markdown":
        ext = "md"
    allowed = RESUME_EXTENSIONS if document_type == DOC_RESUME else SUPPORTING_EXTENSIONS
    if ext not in allowed:
        label = "PDF or DOCX" if document_type == DOC_RESUME else "PDF, DOCX, TXT or Markdown"
        raise AnalysisError(f"Unsupported file type '.{ext}'. Allowed: {label}.")
    data = file_storage.read()
    max_len = int(app.config.get("MAX_CONTENT_LENGTH") or 5 * 1024 * 1024)
    if len(data) > max_len:
        raise AnalysisError(f"{filename} is too large (max {max_len // (1024 * 1024)} MB).")
    if not data:
        raise AnalysisError(f"{filename} is empty.")
    if ext == "pdf" and not data.startswith(b"%PDF"):
        raise AnalysisError(f"{filename} is not a valid PDF.")
    stored = f"{uuid4().hex}_{filename}"
    dest = _analysis_dir(analysis.id, app) / stored
    dest.write_bytes(data)
    doc = GapDocument(
        analysis_id=analysis.id,
        user_id=analysis.user_id,
        filename=stored,
        original_filename=filename,
        file_type=ext,
        mime_type=(getattr(file_storage, "mimetype", "") or "")[:128],
        file_size=len(data),
        document_type=document_type,
        processing_status=ANALYSIS_PENDING,
    )
    db.session.add(doc)
    db.session.flush()
    return doc


def _store_job_description(analysis: GapAnalysis) -> GapDocument:
    existing = GapDocument.query.filter_by(
        analysis_id=analysis.id, document_type=DOC_JOB_DESCRIPTION
    ).first()
    if existing is not None:
        return existing
    doc = GapDocument(
        analysis_id=analysis.id,
        user_id=analysis.user_id,
        filename="",
        original_filename="Job description",
        file_type="txt",
        mime_type="text/plain",
        file_size=len((analysis.job_description_text or "").encode("utf-8")),
        document_type=DOC_JOB_DESCRIPTION,
        processing_status=ANALYSIS_PENDING,
    )
    db.session.add(doc)
    db.session.flush()
    return doc


def _extract_units(doc: GapDocument, analysis: GapAnalysis, app):
    if doc.document_type == DOC_JOB_DESCRIPTION:
        return extract_text(analysis.job_description_text, section="Job description")
    path = _analysis_dir(analysis.id, app) / doc.filename
    return extract_file(path, file_type=doc.file_type, mime_type=doc.mime_type)


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------
_STATUS_ORDER = {"not_demonstrated": 0, "needs_verification": 1, "partial": 2, "strong": 3}


def skill_priority(skill: GapSkill, topic_priority: str | None = None) -> str:
    """High/medium/low preparation priority for one classified requirement."""
    if topic_priority in {"high", "medium", "low"}:
        return topic_priority
    required = skill.importance == IMPORTANCE_REQUIRED
    if required and skill.status in {STATUS_NOT_DEMONSTRATED, STATUS_NEEDS_VERIFICATION}:
        return "high"
    if required or skill.status in {STATUS_NOT_DEMONSTRATED, STATUS_NEEDS_VERIFICATION}:
        return "medium"
    return "low"


def report_data(analysis: GapAnalysis) -> dict:
    """Assemble the single-pass report view model (no duplicated sections).

    Skills are classified once and reused by the coverage table, the priority
    gaps and the grouped questions; evidence is only exposed as small source
    references, never as a second raw-text section.
    """
    skills = analysis.skills.all()
    grouped: dict[str, list[GapSkill]] = {}
    for skill in skills:
        grouped.setdefault(skill.category or "Other", []).append(skill)
    topics = analysis.learning_topics.all()
    by_priority: dict[str, list[GapLearningTopic]] = {"high": [], "medium": [], "low": []}
    for topic in topics:
        by_priority.setdefault(topic.priority, []).append(topic)

    topic_priority_by_skill = {
        t.skill_id: t.priority for t in topics if t.skill_id is not None
    }
    priority_by_skill = {
        s.id: skill_priority(s, topic_priority_by_skill.get(s.id)) for s in skills
    }

    questions_by_skill: list[dict] = []
    grouped_questions: dict[str, dict] = {}
    for question in analysis.questions.all():
        entry = grouped_questions.get(question.skill)
        if entry is None:
            skill_row = next((s for s in skills if s.id == question.skill_id), None)
            entry = {
                "skill": question.skill,
                "status": skill_row.status if skill_row else None,
                "priority": priority_by_skill.get(skill_row.id, "medium") if skill_row else "medium",
                "questions": [],
            }
            grouped_questions[question.skill] = entry
            questions_by_skill.append(entry)
        entry["questions"].append(question)
    questions_by_skill.sort(key=lambda e: (
        {"high": 0, "medium": 1, "low": 2}.get(e["priority"], 3),
        _STATUS_ORDER.get(e["status"] or "", 9),
        e["skill"].casefold(),
    ))

    gaps = [s for s in skills if s.status != STATUS_STRONG]
    gaps.sort(key=lambda s: (
        {"high": 0, "medium": 1, "low": 2}.get(priority_by_skill.get(s.id, "medium"), 3),
        _STATUS_ORDER.get(s.status, 9),
        s.skill.casefold(),
    ))
    source_refs = {s.id: _source_refs(s) for s in skills}
    return {
        "analysis": analysis,
        "skills": skills,
        "skill_groups": grouped,
        "topics": topics,
        "topics_by_priority": by_priority,
        "questions": analysis.questions.all(),
        "questions_by_skill": questions_by_skill,
        "documents": analysis.documents.order_by(GapDocument.id).all(),
        "status_labels": STATUS_LABELS,
        "priority_by_skill": priority_by_skill,
        "source_refs": source_refs,
        "strong_skills": [s for s in skills if s.status == STATUS_STRONG][:4],
        "gap_skills": gaps,
        "priority_areas": gaps[:5],
        "completed_topics": sum(1 for t in topics if t.completed),
        "total_topics": len(topics),
    }


def _source_refs(skill: GapSkill, limit: int = 2) -> list[dict]:
    """Small de-duplicated source references for the coverage table."""
    refs: list[dict] = []
    seen: set[tuple] = set()
    for ev in skill.evidence.order_by(GapEvidence.id).limit(6):
        key = (ev.document_id, ev.document_name, ev.page_number)
        if key in seen:
            continue
        seen.add(key)
        refs.append({
            "document_id": ev.document_id,
            "document_name": _short_doc_name(ev.document_name),
            "document_type": ev.document_type,
            "page_number": ev.page_number,
        })
        if len(refs) >= limit:
            break
    return refs


def _short_doc_name(name: str) -> str:
    base = (name or "Document").rsplit("/", 1)[-1]
    return base if len(base) <= 42 else base[:39] + "…"


def latest_resume_id(user_id: int) -> int | None:
    resume = Resume.query.filter_by(user_id=user_id).order_by(Resume.id.desc()).first()
    return resume.id if resume else None


def _summary(assessments, score: float, counts: dict) -> str:
    total = len(assessments)
    strong = counts.get("strong", 0)
    gaps = total - strong
    return (
        f"Preparation estimate: {score:.0f}% based on the uploaded documents and this job description. "
        f"{strong} of {total} requirements show strong evidence; {gaps} need preparation. "
        "This is an estimate, not a validated probability of getting hired."
    )


def _norm_key(skill: str) -> str:
    from app.knowledge_gap.preprocessing import normalize_skill

    return normalize_skill(skill).casefold()


def _safe_error(exc: Exception) -> str:
    message = str(exc or "").strip()
    if isinstance(exc, (AnalysisError, DocumentIngestionError)):
        return message[:2000]
    return "The analysis failed while processing your documents. Please check the files and try again."[:2000]
