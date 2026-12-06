"""Interview Knowledge Gap Detector tests.

Covers document extraction (PDF page metadata, DOCX/TXT sections), NLP
preprocessing, section-aware chunking, dynamic requirement extraction,
evidence-based classification, readiness scoring, roadmap/question generation,
the full RAG pipeline (real embeddings in one end-to-end test), report
persistence, user isolation, rerun/delete and the UI routes.
"""
from __future__ import annotations

import io
import uuid

import pytest
from werkzeug.datastructures import FileStorage

from app import create_app
from app.config import Config
from app.extensions import db


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _docx_bytes(text: str) -> bytes:
    import docx

    buf = io.BytesIO()
    document = docx.Document()
    for line in text.splitlines():
        document.add_paragraph(line)
    document.save(buf)
    return buf.getvalue()


def _minimal_pdf(text: str) -> bytes:
    lines = [ln for ln in text.splitlines() if ln.strip()] or [text or "text"]
    stream = b"BT /F1 12 Tf 72 720 Td " + b" Tj ".join(
        [f"({ln}) Tj".encode() for ln in lines] + [b""]
    ) + b"ET"
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length " + str(len(stream)).encode() + b">>\nstream\n" + stream + b"\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += b"trailer<</Size " + str(len(objects) + 1).encode() + b"/Root 1 0 R>>\nstartxref\n" + str(xref).encode() + b"\n%%EOF"
    return bytes(out)


RESUME = """Jane Candidate
Summary
Python developer with 4 years of experience building Flask APIs.

Technical Skills
Python, Flask, SQL, MySQL, Docker

Experience
Backend Developer at Acme Corp
- Built REST APIs with Flask and SQLAlchemy
- Designed MySQL schemas

Projects
Document Search Assistant
- Implemented embeddings and retrieval with ChromaDB
- Designed chunking strategies

Education
B.Tech Computer Science
"""

JOB_DESCRIPTION = """Python AI/ML Engineer

Requirements:
- 4+ years of professional experience with Python
- Backend development with Flask and REST APIs
- Strong SQL and MySQL skills
- Experience with TensorFlow or PyTorch for deep learning
- Excellent communication and teamwork

Preferred:
- Docker and AWS experience
"""


class _GapTestConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    NVIDIA_API_KEY = ""
    NVIDIA_CHAT_MODEL = ""


@pytest.fixture()
def gap_app(tmp_path):
    collection = f"test_gap_{uuid.uuid4().hex[:8]}"

    class T(_GapTestConfig):
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        KNOWLEDGE_GAP_UPLOAD_FOLDER = str(tmp_path / "uploads" / "knowledge_gap")
        RAG_VECTOR_STORE_PATH = str(tmp_path / "vector_store")
        KNOWLEDGE_GAP_COLLECTION_NAME = collection

    app = create_app(T)
    with app.app_context():
        db.create_all()
    yield app
    with app.app_context():
        db.session.remove()
        db.drop_all()


def _add_user(app, email: str) -> int:
    from app.models.user import User

    user = User(email=email)
    user.set_password("secret123")
    db.session.add(user)
    db.session.commit()
    return user.id


def _resume_file(data: bytes | None = None, filename: str = "resume.docx"):
    return FileStorage(stream=io.BytesIO(data or _docx_bytes(RESUME)), filename=filename)


# ---------------------------------------------------------------------------
# 1. Extraction
# ---------------------------------------------------------------------------
def test_docx_extraction_keeps_sections(tmp_path):
    from app.knowledge_gap.extraction import extract_file

    path = tmp_path / "resume.docx"
    path.write_bytes(_docx_bytes(RESUME))
    units = extract_file(path)
    assert units
    sections = {u.section for u in units if u.section}
    assert "Technical Skills" in sections or "skills" in {s.lower() for s in sections}
    assert all(u.page_number >= 1 for u in units)


def test_pdf_extraction_preserves_page_numbers(tmp_path):
    from app.knowledge_gap.extraction import extract_file

    path = tmp_path / "resume.pdf"
    path.write_bytes(_minimal_pdf("Python developer with Flask and SQL experience."))
    units = extract_file(path)
    assert units
    assert units[0].page_number == 1
    assert "Flask" in units[0].text


def test_txt_extraction_splits_by_heading(tmp_path):
    from app.knowledge_gap.extraction import extract_file

    path = tmp_path / "notes.txt"
    path.write_text("Technical Skills\nPython, Flask\n\nProjects\nBuilt a RAG assistant.", encoding="utf-8")
    units = extract_file(path)
    assert len(units) >= 2
    assert any((u.section or "").lower().startswith("projects") for u in units)


def test_invalid_file_type_raises(tmp_path):
    from app.knowledge_gap.extraction import extract_file
    from app.rag.exceptions import DocumentIngestionError

    path = tmp_path / "file.bin"
    path.write_bytes(b"x")
    with pytest.raises(DocumentIngestionError):
        extract_file(path)


# ---------------------------------------------------------------------------
# 2. Preprocessing / 3. Chunking
# ---------------------------------------------------------------------------
def test_preprocessing_preserves_technical_terms():
    from app.knowledge_gap.preprocessing import contains_alias, normalize_skill, split_sentences

    sentences = split_sentences("I use C++ and Node.js daily. E.g. this stays together.")
    assert len(sentences) == 2
    assert normalize_skill("sklearn") == "Scikit-learn"
    assert contains_alias("Built APIs in C++", ["c++"])
    assert not contains_alias("Wrote C code", ["c++"])


def test_chunking_keeps_section_and_page_metadata(tmp_path):
    from app.knowledge_gap.chunking import chunk_units
    from app.knowledge_gap.extraction import extract_file

    path = tmp_path / "resume.docx"
    path.write_bytes(_docx_bytes(RESUME))
    units = extract_file(path)
    chunks = chunk_units(
        units, document_id=7, document_name="resume.docx", document_type="resume",
        user_id=3, analysis_id=11, collection="gap_analysis_11", chunk_size=400, chunk_overlap=50,
    )
    assert chunks
    for chunk in chunks:
        assert chunk.metadata["user_id"] == 3
        assert chunk.metadata["analysis_id"] == 11
        assert chunk.metadata["document_id"] == 7
        assert chunk.metadata["page_number"] >= 1
        assert chunk.text.strip()


# ---------------------------------------------------------------------------
# 4. Requirement extraction
# ---------------------------------------------------------------------------
def test_requirement_extraction_is_dynamic_and_grouped():
    from app.knowledge_gap.requirement_analyzer import analyze_requirements

    role, requirements = analyze_requirements(JOB_DESCRIPTION)
    skills = {r.skill for r in requirements}
    categories = {r.category for r in requirements}
    assert "Python" in skills
    assert "Flask" in skills
    assert any(r.kind == "experience" for r in requirements)
    assert any(r.kind == "soft" for r in requirements)
    assert "Programming" in categories
    assert all(r.category for r in requirements)


def test_requirement_importance_follows_jd_sections():
    from app.models.knowledge_gap import IMPORTANCE_PREFERRED, IMPORTANCE_REQUIRED
    from app.knowledge_gap.requirement_analyzer import analyze_requirements

    _role, requirements = analyze_requirements(JOB_DESCRIPTION)
    by_skill = {r.skill: r for r in requirements}
    assert by_skill["Python"].importance == IMPORTANCE_REQUIRED
    assert by_skill["Docker"].importance in {IMPORTANCE_PREFERRED, IMPORTANCE_REQUIRED}
    assert any(r.importance == IMPORTANCE_PREFERRED for r in requirements)


# ---------------------------------------------------------------------------
# 5. Evidence classification + scoring
# ---------------------------------------------------------------------------
def _req(skill="Python", category="Programming"):
    from app.knowledge_gap.requirement_analyzer import Requirement

    return Requirement(skill=skill, category=category)


def _hit(text, similarity=0.8, section="projects", match_type="hybrid"):
    from app.knowledge_gap.evidence_retriever import EvidenceHit

    return EvidenceHit(
        text=text, document_id=1, document_name="resume.docx", document_type="resume",
        page_number=2, section=section, similarity=similarity, match_type=match_type,
    )


def test_classification_strong_partial_and_missing():
    from app.knowledge_gap.gap_analyzer import assess_skills, readiness_score
    from app.models.knowledge_gap import (
        STATUS_NEEDS_VERIFICATION,
        STATUS_NOT_DEMONSTRATED,
        STATUS_PARTIAL,
        STATUS_STRONG,
    )

    strong_req = _req("Python")
    partial_req = _req("SQL", "Databases")
    missing_req = _req("TensorFlow", "Deep Learning")
    weak_req = _req("AWS", "Cloud & DevOps")
    evidence = {
        strong_req.key(): [_hit("Built REST APIs with Python and Flask")],
        partial_req.key(): [_hit("SQL", similarity=0.30, section="skills", match_type="keyword")],
        weak_req.key(): [_hit("Docker containers", similarity=0.42, section="experience", match_type="semantic")],
    }
    assessments = assess_skills([strong_req, partial_req, missing_req, weak_req], evidence)
    by_skill = {a.skill: a for a in assessments}
    assert by_skill["Python"].status == STATUS_STRONG
    assert by_skill["SQL"].status == STATUS_PARTIAL
    assert by_skill["TensorFlow"].status == STATUS_NOT_DEMONSTRATED
    assert by_skill["AWS"].status == STATUS_NEEDS_VERIFICATION
    score = readiness_score(assessments)
    assert 0 <= score <= 100


def test_python_explicitly_listed_is_never_not_demonstrated():
    """Regression: Python in the resume must not be 'Not demonstrated'."""
    from app.knowledge_gap.gap_analyzer import assess_skills
    from app.knowledge_gap.preprocessing import aliases_for_skill
    from app.models.knowledge_gap import STATUS_NOT_DEMONSTRATED, STATUS_PARTIAL, STATUS_STRONG

    # Compound requirement names still resolve to the Python registry aliases.
    assert "python" in aliases_for_skill("Python Programming")

    req = _req("Python Programming")
    hits = [
        _hit("TECHNICAL SKILLS\nPython, Flask, SQL, MySQL", section="skills", similarity=0.45, match_type="keyword"),
        _hit("Built REST APIs with Flask and SQLAlchemy", section="experience", similarity=0.38, match_type="semantic"),
    ]
    assessment = assess_skills([req], {req.key(): hits})[0]
    assert assessment.status != STATUS_NOT_DEMONSTRATED
    assert assessment.status in {STATUS_PARTIAL, STATUS_STRONG}
    assert "Python" in assessment.evidence_summary


def test_practical_project_mention_is_strong():
    from app.knowledge_gap.gap_analyzer import assess_skills
    from app.models.knowledge_gap import STATUS_STRONG

    req = _req("Machine Learning", "Machine Learning")
    hits = [_hit(
        "Loan Approval Prediction project: trained classification models with Scikit-learn and evaluated precision and recall",
        section="projects", similarity=0.55, match_type="keyword",
    )]
    assessment = assess_skills([req], {req.key(): hits})[0]
    assert assessment.status == STATUS_STRONG
    assert "Loan Approval" in assessment.evidence_summary or "classification" in assessment.evidence_summary.lower()


def test_contact_header_is_not_indexed_as_evidence():
    from app.knowledge_gap.chunking import is_low_signal

    header = "Gunjan Sharma\ngunjan@example.com | +91 98765 43210 | linkedin.com/in/gunjan"
    assert is_low_signal(header) is True
    assert is_low_signal("Python") is True  # bare heading
    assert is_low_signal("Built REST APIs with Flask and SQLAlchemy for a billing service") is False


def test_llm_cannot_mark_skill_strong_without_evidence(monkeypatch):
    from app.knowledge_gap import gap_analyzer

    req = _req("TensorFlow", "Deep Learning")
    monkeypatch.setattr(gap_analyzer, "ai_configured", lambda _s: True)
    monkeypatch.setattr(gap_analyzer, "llm_json", lambda *a, **k: {
        "assessments": [{"skill": "TensorFlow", "status": "strong", "gap_reason": "Invented"}]
    })
    assessments = gap_analyzer.assess_skills([req], {}, ai_service=object())
    assert assessments[0].status == "not_demonstrated"


# ---------------------------------------------------------------------------
# 6. Roadmap + questions
# ---------------------------------------------------------------------------
def test_roadmap_only_covers_gaps():
    from app.knowledge_gap.gap_analyzer import assess_skills
    from app.knowledge_gap.roadmap_generator import generate_roadmap
    from app.models.knowledge_gap import PRIORITY_HIGH

    python = _req("Python")
    tensor = _req("TensorFlow", "Deep Learning")
    assessments = assess_skills([python, tensor], {python.key(): [_hit("Built REST APIs with Python and Flask")]})
    topics, questions = generate_roadmap(assessments)
    assert topics
    assert all(t.topic != "Python" for t in topics)
    assert any(t.topic == "TensorFlow" and t.priority == PRIORITY_HIGH for t in topics)
    assert questions and all(q.skill != "Python" for q in questions)


def test_high_priority_gap_gets_more_questions_and_no_near_duplicates():
    from app.knowledge_gap.gap_analyzer import assess_skills
    from app.knowledge_gap.roadmap_generator import generate_roadmap
    from app.models.knowledge_gap import PRIORITY_HIGH, PRIORITY_LOW

    high_req = _req("TensorFlow", "Deep Learning")      # required, no evidence
    low_req = _req("Redux", "Frontend")                  # preferred, only listed
    low_req.importance = "preferred"
    assessments = assess_skills(
        [high_req, low_req],
        {low_req.key(): [_hit("Redux", section="skills", similarity=0.3, match_type="keyword")]},
    )
    topics, questions = generate_roadmap(assessments)
    high_priority = next(t for t in topics if t.topic == "TensorFlow").priority
    low_priority = next(t for t in topics if t.topic == "Redux").priority
    assert high_priority == PRIORITY_HIGH
    assert low_priority == PRIORITY_LOW
    tf = [q for q in questions if q.skill == "TensorFlow"]
    redux = [q for q in questions if q.skill == "Redux"]
    assert len(tf) >= 4
    assert len(tf) > len(redux)
    # No near-duplicate wording.
    texts = [q.question.lower() for q in questions]
    assert len(texts) == len(set(texts))


# ---------------------------------------------------------------------------
# 7. Full pipeline (fakes for embeddings)
# ---------------------------------------------------------------------------
def _patch_fast_pipeline(monkeypatch):
    from app.knowledge_gap import evidence_retriever, report_service
    from app.knowledge_gap.evidence_retriever import EvidenceHit
    from app.knowledge_gap.preprocessing import aliases_for_skill, contains_alias

    state = {"chunks": []}

    def fake_index(chunks, *, analysis_id, user_id, app=None):
        state["chunks"] = list(chunks)
        return len(chunks)

    def fake_load(analysis_id, user_id, app=None):
        return [
            {"chunk_id": c.metadata["chunk_id"], "text": c.text, "metadata": c.metadata}
            for c in state["chunks"]
        ]

    def fake_semantic(requirement, *, user_id, collection, document_ids, top_k,
                      similarity_threshold, app=None):
        aliases = aliases_for_skill(requirement.skill)
        hits = []
        for chunk in state["chunks"]:
            if contains_alias(chunk.text, aliases):
                meta = chunk.metadata
                hits.append(EvidenceHit(
                    text=chunk.text, document_id=meta["document_id"],
                    document_name=meta["document_name"], document_type=meta["document_type"],
                    page_number=meta["page_number"], section=meta.get("section"),
                    similarity=0.8, match_type="keyword",
                ))
        return hits

    monkeypatch.setattr(report_service, "index_chunks", fake_index)
    monkeypatch.setattr(report_service, "load_analysis_chunks", fake_load)
    monkeypatch.setattr(evidence_retriever, "_semantic_hits", fake_semantic)
    return state


def test_full_pipeline_persists_report_and_isolates_users(gap_app, monkeypatch):
    _patch_fast_pipeline(monkeypatch)
    from app.knowledge_gap.report_service import (
        create_analysis, delete_analysis, get_analysis, rerun_analysis,
    )
    from app.models.knowledge_gap import GapEvidence, GapQuestion, GapSkill

    with gap_app.app_context():
        alice = _add_user(gap_app, "alice@example.com")
        bob = _add_user(gap_app, "bob@example.com")
        analysis = create_analysis(
            alice, resume_file=_resume_file(), job_description_text=JOB_DESCRIPTION,
            job_title="Python AI/ML Engineer", app=gap_app,
        )
        assert analysis.status == "COMPLETED"
        assert analysis.requirement_count >= 3
        assert 0 <= analysis.readiness_score <= 100
        skills = {s.skill: s for s in GapSkill.query.filter_by(analysis_id=analysis.id)}
        # Python is explicitly listed in the resume: never "not demonstrated".
        assert skills["Python"].status in {"strong", "partial"}
        assert skills["TensorFlow"].status != "strong"
        assert GapEvidence.query.filter_by(skill_id=skills["Python"].id).count() >= 1
        assert GapQuestion.query.filter_by(analysis_id=analysis.id).count() >= 1
        # user isolation
        assert get_analysis(analysis.id, bob) is None
        # the full report page renders with real data (skills/topics/questions/evidence)
        client = gap_app.test_client()
        from tests.conftest import login

        login(client, email="alice@example.com")
        page = client.get(f"/knowledge-gap/{analysis.id}")
        assert page.status_code == 200
        body = page.get_data(as_text=True)
        assert "Overall job readiness" in body
        assert "Skill coverage" in body
        assert "Priority knowledge gaps" in body
        assert "Interview preparation questions" in body
        assert "Recommended preparation plan" in body
        assert client.get("/knowledge-gap/history").status_code == 200
        # One consolidated coverage table: each skill appears exactly once and
        # the duplicate evidence / bottom skill list sections are gone.
        assert body.count('id="skill-coverage"') == 1
        assert "Evidence and sources" not in body
        assert "kg-evidence-summary-title" not in body  # old per-skill evidence details
        assert body.count('class="kg-skill-name"') == len(skills)
        expected_gaps = sum(1 for s in skills.values() if s.status != "strong")
        assert body.count('class="kg-gap-card"') == expected_gaps
        # Source references stay accurate and de-duplicated per (document, page).
        from app.knowledge_gap.report_service import _source_refs

        refs = _source_refs(skills["Python"])
        assert refs and all(r["document_name"] for r in refs)
        assert len({(r["document_name"], r["page_number"]) for r in refs}) == len(refs)
        # rerun keeps the old report and creates a new one
        rerun = rerun_analysis(analysis.id, alice, app=gap_app)
        assert rerun.id != analysis.id
        assert get_analysis(analysis.id, alice) is not None
        # delete removes the rerun
        assert delete_analysis(rerun.id, alice, app=gap_app) is True
        assert get_analysis(rerun.id, alice) is None


# ---------------------------------------------------------------------------
# 7b. Fast path: AI refinement is optional and time-bounded
# ---------------------------------------------------------------------------
class _ExplodingService:
    """Configured AI service that must never be called on the fast path."""

    configured = True

    def __init__(self):
        self.calls = 0

    def complete(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("AI must not be called when refinement is disabled")


def test_gap_ai_is_budgeted_and_fails_fast():
    from app.ai.exceptions import AIConfigurationError
    from app.knowledge_gap.llm import GapAI, ai_configured

    class _FailingService:
        configured = True

        def __init__(self):
            self.calls = 0
            self.timeouts = []

        def complete(self, prompt, **kwargs):
            self.calls += 1
            self.timeouts.append(kwargs.get("timeout"))
            raise RuntimeError("provider down")

    service = _FailingService()
    gap_ai = GapAI(service, budget_seconds=30, call_timeout=7)
    assert ai_configured(gap_ai) is True
    with pytest.raises(RuntimeError):
        gap_ai.complete("prompt")
    # One failure disables the rest of the run: no repeated waits.
    assert ai_configured(gap_ai) is False
    with pytest.raises(AIConfigurationError):
        gap_ai.complete("prompt")
    assert service.calls == 1
    assert service.timeouts == [7]


def test_analysis_without_ai_refinement_never_calls_llm(gap_app, monkeypatch):
    _patch_fast_pipeline(monkeypatch)
    from app.knowledge_gap.report_service import create_analysis

    with gap_app.app_context():
        user_id = _add_user(gap_app, "fast@example.com")
        service = _ExplodingService()
        analysis = create_analysis(
            user_id, resume_file=_resume_file(), job_description_text=JOB_DESCRIPTION,
            ai_service=service, use_ai=False, app=gap_app,
        )
        assert analysis.status == "COMPLETED"
        assert service.calls == 0


CONTACT_RESUME = """Gunjan Sharma
gunjan.sharma@example.com | +91 98765 43210 | linkedin.com/in/gunjan

Technical Skills
Python, Flask, SQL

Experience
Backend Developer - built REST APIs with Flask and MySQL
"""


def test_contact_details_are_never_shown_as_evidence(gap_app, monkeypatch):
    """Header/contact material stays in the page viewer, never in the report."""
    _patch_fast_pipeline(monkeypatch)
    from app.knowledge_gap.report_service import create_analysis
    from app.models.knowledge_gap import GapPage
    from tests.conftest import login

    with gap_app.app_context():
        user_id = _add_user(gap_app, "contact@example.com")
        analysis = create_analysis(
            user_id,
            resume_file=_resume_file(_docx_bytes(CONTACT_RESUME)),
            job_description_text=JOB_DESCRIPTION,
            app=gap_app,
        )
        assert analysis.status == "COMPLETED"
        # The extracted page viewer keeps the complete original text.
        page_text = " ".join(p.original_text for p in GapPage.query.filter_by(user_id=user_id).all())
        assert "gunjan.sharma@example.com" in page_text

    client = gap_app.test_client()
    login(client, email="contact@example.com")
    body = client.get(f"/knowledge-gap/{analysis.id}").get_data(as_text=True)
    assert "gunjan.sharma@example.com" not in body
    assert "98765" not in body


# ---------------------------------------------------------------------------
# 8. Real embeddings / retrieval end-to-end
# ---------------------------------------------------------------------------
def test_real_rag_pipeline_end_to_end(gap_app):
    from app.knowledge_gap.report_service import create_analysis
    from app.models.knowledge_gap import GapEvidence, GapSkill

    with gap_app.app_context():
        user_id = _add_user(gap_app, "real@example.com")
        analysis = create_analysis(
            user_id,
            resume_file=_resume_file(),
            job_description_text=(
                "Python Backend Engineer\nRequirements:\n"
                "- Strong Python programming\n- Flask REST APIs\n- SQL and MySQL\n"
                "- TensorFlow deep learning\n"
            ),
            job_title="Python Backend Engineer",
            app=gap_app,
        )
        assert analysis.status == "COMPLETED"
        skills = {s.skill: s for s in GapSkill.query.filter_by(analysis_id=analysis.id)}
        assert skills["Python"].status in {"strong", "partial"}
        assert skills["TensorFlow"].status != "strong"
        python = skills["Python"]
        evidence = GapEvidence.query.filter_by(skill_id=python.id).all()
        assert evidence
        assert all(e.document_name for e in evidence)
        assert any(e.page_number for e in evidence)


# ---------------------------------------------------------------------------
# 9. Routes / UI
# ---------------------------------------------------------------------------
def test_routes_require_auth(client):
    for path in ("/knowledge-gap/", "/knowledge-gap/history"):
        response = client.get(path, follow_redirects=False)
        assert response.status_code in (302, 401)


def test_landing_page_renders(client):
    from tests.conftest import register

    register(client)
    response = client.get("/knowledge-gap/")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "Discover Your Interview Knowledge Gaps" in body
    assert "Analyze My Skills" in body


def test_analyze_rejects_missing_resume_and_short_jd(client):
    from tests.conftest import register

    register(client)
    response = client.post(
        "/knowledge-gap/analyze",
        data={"job_description": "short"},
        follow_redirects=True,
    )
    body = response.get_data(as_text=True)
    assert "at least 50 characters" in body or "Upload your resume" in body


def test_report_and_document_ownership(gap_app):
    from app.models.knowledge_gap import GapAnalysis, GapDocument, GapPage

    client = gap_app.test_client()
    from tests.conftest import register

    register(client, email="owner@example.com")
    with gap_app.app_context():
        from app.models.user import User
        owner = User.query.filter_by(email="owner@example.com").first()
        analysis = GapAnalysis(
            user_id=owner.id, title="Owner analysis", target_role="Engineer",
            job_description_text="x" * 80, status="COMPLETED",
        )
        db.session.add(analysis)
        db.session.flush()
        doc = GapDocument(
            analysis_id=analysis.id, user_id=owner.id, filename="f.docx",
            original_filename="resume.docx", file_type="docx", document_type="resume",
        )
        db.session.add(doc)
        db.session.flush()
        db.session.add(GapPage(document_id=doc.id, user_id=owner.id, page_number=1, original_text="Python"))
        db.session.commit()
        analysis_id, doc_id = analysis.id, doc.id

    assert client.get(f"/knowledge-gap/{analysis_id}").status_code == 200
    assert client.get(f"/knowledge-gap/documents/{doc_id}/page/1").status_code == 200

    other = gap_app.test_client()
    register(other, email="other@example.com")
    assert other.get(f"/knowledge-gap/{analysis_id}").status_code == 404
    assert other.get(f"/knowledge-gap/documents/{doc_id}/page/1").status_code == 404
    assert other.get(f"/knowledge-gap/documents/{doc_id}/file").status_code == 404


def test_practice_without_ai_config_creates_no_session(gap_app):
    from app.models.interview import InterviewSession
    from app.models.knowledge_gap import GapAnalysis, GapSkill

    client = gap_app.test_client()
    from tests.conftest import register

    register(client, email="practice@example.com")
    with gap_app.app_context():
        from app.models.user import User
        user = User.query.filter_by(email="practice@example.com").first()
        analysis = GapAnalysis(
            user_id=user.id, title="A", target_role="Engineer",
            job_description_text="x" * 80, status="COMPLETED",
        )
        db.session.add(analysis)
        db.session.flush()
        db.session.add(GapSkill(
            analysis_id=analysis.id, user_id=user.id, skill="TensorFlow",
            category="Deep Learning", status="not_demonstrated",
        ))
        db.session.commit()
        analysis_id = analysis.id
    response = client.post(f"/knowledge-gap/{analysis_id}/practice", follow_redirects=True)
    assert response.status_code == 200
    with gap_app.app_context():
        assert InterviewSession.query.count() == 0
