"""Tests for the LangChain RAG foundation + resume → job recommendation flow.

Covers the 17 required areas:
PDF/DOCX/TXT loading, text splitting, embedding generation, Chroma persistence,
job ingestion, duplicate prevention, retrieval, retrieval metadata, empty
collections, the RAG prompt, LLM response handling (real adapter chain + fake
LLM), invalid response handling, resume upload integration, candidate
ownership/isolation and the end-to-end recommendation flow.
"""
from __future__ import annotations

import io
import json

import pytest
from langchain.schema import Document

from app import create_app
from app.config import Config
from app.extensions import db


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _RagTestApp(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    NVIDIA_API_KEY = ""
    NVIDIA_CHAT_MODEL = ""
    RAG_ENABLED = True
    RAG_VECTOR_STORE_PATH = "unused"
    RAG_JOB_COLLECTION_NAME = "test_jobs"
    RAG_COLLECTION_NAME = "test_knowledge"


def _app_class(store_path: str):
    class _App(_RagTestApp):
        RAG_VECTOR_STORE_PATH = store_path
    return _App


def _rag_app(store_path: str):
    app = create_app(_app_class(store_path))
    with app.app_context():
        db.create_all()
    return app


def _add_user(app, email: str):
    """Create a user; caller must be inside ``app.app_context()``."""
    from app.models.user import User

    user = User(email=email)
    user.set_password("secret123")
    db.session.add(user)
    db.session.commit()
    return user.id


def _add_resume(app, user_id: int, text: str, filename: str = "resume.pdf"):
    """Create a Resume row with raw text; caller must be inside ``app.app_context()``."""
    from app.models.resume import Resume

    resume = Resume(
        user_id=user_id,
        filename=filename,
        stored_filename=f"stored_{filename}",
        file_size=10,
        status="parsed",
    )
    resume.raw_text = text
    db.session.add(resume)
    db.session.commit()
    return resume.id


def _add_job(app, user_id: int, title: str, raw_text: str):
    """Create a JobDescription row; caller must be inside ``app.app_context()``."""
    from app.models.job_description import JobDescription

    job = JobDescription(user_id=user_id, title=title, raw_text=raw_text)
    db.session.add(job)
    db.session.commit()
    return job


def _minimal_pdf(text: str) -> bytes:
    """Build a tiny but valid PDF with one page of Helvetica text."""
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


def _make_docx_bytes(text: str) -> bytes:
    import docx
    from io import BytesIO

    buf = BytesIO()
    doc = docx.Document()
    doc.add_paragraph(text)
    doc.save(buf)
    return buf.getvalue()


class _FakeService:
    """Fake ``AIService``: returns a fixed ``ChatResult`` and records calls."""

    def __init__(self, content: str):
        self.content = content
        self.calls = []

    def complete(self, prompt, system="", **kwargs):
        from app.ai.providers.base import ChatResult

        self.calls.append({"prompt": prompt, "system": system})
        return ChatResult(content=self.content, model="fake-llm", provider="fake")


def _fake_llm_adapter(content: str):
    """Return ``(NvidiaLangChainAdapter, service)`` backed by the fake service."""
    from app.rag.llm_adapter import NvidiaLangChainAdapter

    service = _FakeService(content)
    return NvidiaLangChainAdapter(service=service), service


def _fake_llm_json(recommendations=None, no_suitable: bool = False):
    payload = {
        "candidate_summary": "Python developer with Flask and SQL.",
        "recommendations": recommendations or [],
        "suggested_learning_actions": ["More SQL exercises"],
        "retrieval_sources": [],
        "no_suitable_jobs_found": no_suitable,
    }
    return _fake_llm_adapter(json.dumps(payload))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rag_app(tmp_path_factory):
    from app.rag.vector_store import clear_store_cache

    clear_store_cache()
    store_path = str(tmp_path_factory.mktemp("rag_store") / "vector_store")
    return _rag_app(store_path)


# ---------------------------------------------------------------------------
# 1. PDF resume loading
# ---------------------------------------------------------------------------

def test_1_pdf_resume_loading(rag_app, tmp_path):
    from app.rag.document_loader import load_documents

    p = tmp_path / "resume.pdf"
    p.write_bytes(_minimal_pdf("Python developer with Flask and SQL experience."))
    docs = load_documents(p)
    assert docs, "PyPDFLoader should produce documents"
    assert any("Flask" in d.page_content for d in docs)
    assert all(d.metadata.get("source") for d in docs)


# ---------------------------------------------------------------------------
# 2. DOCX resume loading
# ---------------------------------------------------------------------------

def test_2_docx_resume_loading(rag_app, tmp_path):
    from app.rag.document_loader import load_documents

    p = tmp_path / "resume.docx"
    p.write_bytes(_make_docx_bytes("Python developer with Docker and Kubernetes experience."))
    docs = load_documents(p)
    assert docs and any("Docker" in d.page_content for d in docs)
    assert docs[0].metadata.get("source")


# ---------------------------------------------------------------------------
# 3. Text extraction
# ---------------------------------------------------------------------------

def test_3_text_extraction(rag_app, tmp_path):
    from app.rag.document_loader import load_documents

    p = tmp_path / "notes.txt"
    p.write_text("Python, Flask, SQL, Docker. Resume text for the job recommendation pipeline.", encoding="utf-8")
    docs = load_documents(p)
    assert docs
    assert "job recommendation pipeline" in docs[0].page_content


# ---------------------------------------------------------------------------
# 4. Text splitting
# ---------------------------------------------------------------------------

def test_4_text_splitting(rag_app):
    from app.rag.text_splitter import build_splitter, split_documents

    text = "Paragraph one about Python.\n\nParagraph two about Flask and SQLAlchemy.\n\n" + ("More pipeline text. " * 100)
    docs = [Document(page_content=text, metadata={"source": "resume.txt"})]
    chunks = split_documents(docs, chunk_size=200, chunk_overlap=50)
    assert len(chunks) >= 2, "splitter should produce multiple chunks"
    assert all(c.page_content.strip() for c in chunks)
    assert all(c.metadata.get("source") == "resume.txt" for c in chunks)
    splitter = build_splitter(chunk_size=120, chunk_overlap=30)
    assert splitter._chunk_size == 120
    assert splitter._chunk_overlap == 30


# ---------------------------------------------------------------------------
# 5. Embedding generation
# ---------------------------------------------------------------------------

def test_5_embedding_generation(rag_app):
    from app.rag.embeddings import get_embeddings

    emb = get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
    query_vec = emb.embed_query("Python developer skills: python, flask")
    assert isinstance(query_vec, list) and len(query_vec) > 10
    doc_vecs = emb.embed_documents(["python flask sql", "docker kubernetes"])
    assert len(doc_vecs) == 2 and all(len(v) == len(query_vec) for v in doc_vecs)
    # Same model for job indexing and resume queries: dimensions must match.
    assert len(emb.embed_query("second query")) == len(query_vec)


# ---------------------------------------------------------------------------
# 6. Chroma persistence
# ---------------------------------------------------------------------------

def test_6_chroma_persistence(rag_app):
    from app.rag.job_ingestion import get_job_store
    from app.rag.job_ingestion import index_job_description
    from app.rag.vector_store import clear_store_cache, store_count

    with rag_app.app_context():
        user = _add_user(rag_app, "persist@intervia.test")
        job = _add_job(rag_app, user, "Python Backend Engineer", "We need Python, Flask and SQL.")
        result = index_job_description(job)
        assert result["chunks"] >= 1
        assert store_count(get_job_store(rag_app)) >= 1
    # Simulate an application restart: a fresh store instance reads the same
    # persistent directory and still finds the indexed job.
    clear_store_cache()
    assert store_count(get_job_store(rag_app)) >= 1


# ---------------------------------------------------------------------------
# 7. Job document ingestion
# ---------------------------------------------------------------------------

def test_7_job_document_ingestion(rag_app):
    from app.rag.job_ingestion import get_job_store, index_job_description

    with rag_app.app_context():
        user = _add_user(rag_app, "jobs@intervia.test")
        job = _add_job(rag_app, user, "Data Engineer", "We need Python, Spark, SQL and cloud experience.")
        result = index_job_description(job)
        assert result["job_id"] == job.id
        assert result["chunks"] >= 1
        # Unique ids derived from the job id.
        assert len(set(result["ids"])) == len(result["ids"])
        # Metadata present on indexed chunks (other jobs may share the store).
        store = get_job_store(rag_app)
        docs = store.similarity_search(job.raw_text[:50], k=3)
        assert docs and any((d.metadata or {}).get("job_id") == job.id for d in docs)


# ---------------------------------------------------------------------------
# 8. Duplicate prevention
# ---------------------------------------------------------------------------

def test_8_duplicate_prevention(rag_app):
    from app.rag.job_ingestion import index_job_description
    from app.rag.job_ingestion import get_job_store
    from app.rag.vector_store import store_count

    with rag_app.app_context():
        user = _add_user(rag_app, "dup@intervia.test")
        job = _add_job(rag_app, user, "DevOps Engineer", "We need Docker, Kubernetes, Linux and AWS.")
        index_job_description(job)
        first = store_count(get_job_store())
        index_job_description(job)  # re-index the same job
        second = store_count(get_job_store())
        assert first == second, "re-indexing must not duplicate vectors"


# ---------------------------------------------------------------------------
# 9. Job retrieval
# ---------------------------------------------------------------------------

def test_9_job_retrieval(rag_app):
    from app.rag.job_recommendation_chain import dedupe_jobs_by_id, retrieve_jobs_for_resume_query

    with rag_app.app_context():
        docs = retrieve_jobs_for_resume_query("Python developer with Flask and SQL experience")
        assert docs, "retriever should find indexed jobs"
        metas = [d.metadata or {} for d in docs]
        assert any(m.get("job_id") for m in metas)
        # Deduplication by job_id
        deduped = dedupe_jobs_by_id(docs, top_k=5)
        ids = [m.get("job_id") for m in metas if m.get("job_id") is not None]
        assert len(ids) == len(set(ids)), "no duplicate jobs"
        assert len(deduped) <= len(docs)


# ---------------------------------------------------------------------------
# 10. Retrieval metadata
# ---------------------------------------------------------------------------

def test_10_retrieval_metadata(rag_app):
    from app.rag.job_ingestion import get_job_store

    with rag_app.app_context():
        docs = get_job_store(rag_app).similarity_search("python", k=5)
        assert docs
        for d in docs:
            meta = d.metadata or {}
            for key in ("job_id", "job_title", "document_id"):
                assert key in meta, f"missing metadata key {key}"


# ---------------------------------------------------------------------------
# 11. Empty collection handling
# ---------------------------------------------------------------------------

def test_11_empty_collection_handling(tmp_path):
    app = _rag_app(str(tmp_path / "empty_store"))
    with app.app_context():
        db.create_all()
        user = _add_user(app, "empty@intervia.test")
        _add_resume(app, user, "Python developer with Flask experience.")
        from app.rag.job_recommendation_chain import retrieve_jobs_for_resume_query
        from app.rag.job_recommendation_service import recommend_jobs

        docs = retrieve_jobs_for_resume_query("no jobs indexed at all", app=app)
        assert docs == []
        result = recommend_jobs(user_id=user, app=app)
        assert result["ok"] is True
        assert result["no_matches"] is True
        assert result["recommendations"] == []
        assert result["reason"] == "job_index_empty"


# ---------------------------------------------------------------------------
# 12. RAG prompt construction
# ---------------------------------------------------------------------------

def test_12_rag_prompt_construction(rag_app):
    from app.rag.prompts import JOB_MATCHING_PROMPT

    messages = JOB_MATCHING_PROMPT.format_messages(
        resume_summary="Python, Flask, SQL",
        context="[Job 1] Python Backend Engineer — Acme\nWe need Python and SQL.",
    )
    assert len(messages) == 2
    assert messages[0].type == "system"
    assert messages[1].type == "human"
    assert "job-matching" in messages[0].content
    assert "Retrieved job descriptions" in messages[1].content
    assert "Python Backend Engineer" in messages[1].content


# ---------------------------------------------------------------------------
# 13. LLM response generation
# ---------------------------------------------------------------------------

def test_13_llm_response_generation(rag_app):
    from app.rag.job_recommendation_chain import build_job_matching_chain

    llm, service = _fake_llm_adapter(
        json.dumps({"candidate_summary": "c", "recommendations": [], "no_suitable_jobs_found": True})
    )
    chain = build_job_matching_chain(app=rag_app, llm=llm)
    out = chain.invoke({"resume_summary": "Python, Flask", "context": "[Job 1] Python Dev"})
    assert isinstance(out, str)
    assert "candidate_summary" in out
    assert service.calls, "the LLM must have been invoked"
    assert any("Retrieved job descriptions" in c["prompt"] for c in service.calls)
    assert any("Python" in c["prompt"] for c in service.calls)


# ---------------------------------------------------------------------------
# 14. Invalid response handling
# ---------------------------------------------------------------------------

def test_14_invalid_response_handling(rag_app):
    from app.rag.exceptions import RAGGenerationError
    from app.rag.job_ingestion import index_job_description
    from app.rag.job_recommendation_service import recommend_jobs

    llm, _service = _fake_llm_adapter("this is not valid JSON")
    with rag_app.app_context():
        user = _add_user(rag_app, "badjson@intervia.test")
        job = _add_job(rag_app, user, "Python Backend Engineer", "Python, Flask, SQL.")
        index_job_description(job)
        _add_resume(rag_app, user, "Python developer, Flask, SQL.")
        with pytest.raises(RAGGenerationError):
            recommend_jobs(user_id=user, app=rag_app, llm=llm)


# ---------------------------------------------------------------------------
# 15. Resume upload integration
# ---------------------------------------------------------------------------

def test_15_resume_upload_integration(client):
    from tests.conftest import register

    register(client)
    rv = client.post(
        "/resume/",
        data={"resume": (io.BytesIO(_minimal_pdf("Python developer with Flask, SQL, Docker")), "cv.pdf")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert rv.status_code == 200
    assert b"Review" in rv.data or b"parsed" in rv.data


# ---------------------------------------------------------------------------
# 16. Candidate ownership and access control
# ---------------------------------------------------------------------------

def test_16_candidate_ownership_and_isolation(rag_app):
    from app.rag.job_recommendation_service import get_latest_resume, recommend_jobs

    with rag_app.app_context():
        alice = _add_user(rag_app, "alice@intervia.test")
        bob = _add_user(rag_app, "bob@intervia.test")
        job = _add_job(rag_app, alice, "Python Backend Engineer", "Python, Flask, SQL.")
        from app.rag.job_ingestion import index_job_description

        index_job_description(job)
        _add_resume(rag_app, alice, "Python developer, Flask, SQL, Docker.")
        # Ownership: each user only sees their own latest resume.
        assert get_latest_resume(alice) is not None
        assert get_latest_resume(bob) is None
        # Bob has no resume -> meaningful no-match result (no fabricated jobs).
        llm_bob, _ = _fake_llm_json()
        res_bob = recommend_jobs(user_id=bob, app=rag_app, llm=llm_bob)
        assert res_bob["ok"] is True
        assert res_bob["no_matches"] is True
        assert res_bob["reason"] == "no_resume_uploaded"
        # Alice gets her own resume back.
        llm_alice, _ = _fake_llm_json()
        res_alice = recommend_jobs(user_id=alice, app=rag_app, llm=llm_alice)
        assert res_alice["resume_id"] == get_latest_resume(alice).id


# ---------------------------------------------------------------------------
# 17. End-to-end resume → job recommendation
# ---------------------------------------------------------------------------

def test_18_resume_recommend_route(rag_app):
    client = rag_app.test_client()
    from tests.conftest import login, register

    register(client, email="route18@intervia.test")
    login(client, email="route18@intervia.test")
    rv = client.post(
        "/resume/",
        data={"resume": (io.BytesIO(_minimal_pdf("Python developer, Flask, SQL.")), "cv.pdf")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert rv.status_code == 200
    with rag_app.app_context():
        from app.models.user import User
        from app.models.resume import Resume

        user = User.query.filter_by(email="route18@intervia.test").first()
        resume = Resume.query.filter_by(user_id=user.id).order_by(Resume.id.desc()).first()
        resume_id = resume.id if resume is not None else None
    assert resume_id is not None
    rv = client.get(f"/resume/{resume_id}/recommend")
    assert rv.status_code == 200
    assert b"Job recommendations" in rv.data


def test_19_job_index_routes(rag_app):
    client = rag_app.test_client()
    from tests.conftest import login, register

    register(client, email="route19@intervia.test")
    login(client, email="route19@intervia.test")
    client.post("/jd/", data={"title": "Python Backend Engineer", "raw_text": "We need Python, Flask, SQL, Docker and REST APIs for the backend developer role."}, follow_redirects=True)
    client.post("/jd/", data={"title": "Data Scientist", "raw_text": "We need Python, pandas, machine learning and cloud experience for the data scientist role."}, follow_redirects=True)
    with rag_app.app_context():
        from app.models.job_description import JobDescription
        from app.models.user import User

        user = User.query.filter_by(email="route19@intervia.test").first()
        assert user is not None
        jd_ids = [j.id for j in JobDescription.query.filter_by(user_id=user.id).all()]
    assert jd_ids, "expected job descriptions to be created"
    for jid in jd_ids[:1]:
        rv = client.post(f"/jd/{jid}/index", follow_redirects=True)
        assert rv.status_code == 200
    with rag_app.app_context():
        from app.rag.job_ingestion import get_job_store

        docs = get_job_store(rag_app).similarity_search("python", k=10)
        assert any(d.metadata.get("job_id") in jd_ids for d in docs)
    rv = client.post("/jd/index-all", follow_redirects=True)
    assert rv.status_code == 200


def test_17_end_to_end_recommendation(rag_app):
    from app.rag.job_ingestion import index_job_description
    from app.rag.job_recommendation_service import recommend_jobs

    with rag_app.app_context():
        user = _add_user(rag_app, "e2e@intervia.test")
        resume_id = _add_resume(rag_app, user, "Python developer with Flask, SQL and Docker.")
        job1 = _add_job(rag_app, user, "Python Backend Engineer", "We need Python, Flask and SQL. Docker is a plus.")
        job2 = _add_job(rag_app, user, "Data Scientist", "We need Python, pandas and machine learning.")
        index_job_description(job1)
        index_job_description(job2)

        llm, service = _fake_llm_json(recommendations=[{
            "job_id": job1.id,
            "job_title": "Python Backend Engineer",
            "company": "Acme Inc",
            "match_explanation": "Strong match: Python + Flask + SQL.",
            "matching_skills": ["Python", "Flask", "SQL"],
            "missing_skills": [],
            "experience_compatibility": "Strong fit.",
            "suggested_preparation": ["Build a small Flask REST API"],
        }])
        result = recommend_jobs(user_id=user, app=rag_app, llm=llm)

        assert result["ok"] is True
        assert result["no_matches"] is False
        assert result["resume_id"] == resume_id
        assert len(result["recommendations"]) == 1
        rec = result["recommendations"][0]
        assert rec["job_title"] == "Python Backend Engineer"
        assert rec["matching_skills"] == ["Python", "Flask", "SQL"]
        assert result["sources"], "retrieval sources must be present"
        assert any(s["job_id"] == job1.id for s in result["sources"])
        assert any("Python Backend Engineer" in c["prompt"] for c in service.calls)
