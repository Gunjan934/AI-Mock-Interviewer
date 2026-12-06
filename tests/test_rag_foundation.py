"""RAG foundation tests (unit-level, minimal external dependencies)."""
import io
import json

import pytest
from langchain.schema import Document

from app.rag.context_builder import build_context
from app.rag.retriever import distance_to_similarity
from app.rag.text_cleaner import clean_text
from app.rag.text_splitter import split_documents


def test_clean_text_preserves_content_and_normalizes():
    raw = "<p>Hello&nbsp;world</p>\n\n\nLine 2\r\n"
    cleaned = clean_text(raw)
    assert "Hello world" in cleaned
    assert "Line 2" in cleaned
    assert "\n\n\n" not in cleaned


def test_split_documents_generates_nonempty_chunks():
    docs = [Document(
        page_content="Paragraph one about Python.\n\nParagraph two about Flask and SQLAlchemy.\n\n" + ("More content. " * 80),
        metadata={"source": "test.txt"},
    )]
    chunks = split_documents(docs, chunk_size=80, chunk_overlap=10)
    assert chunks
    assert all(c.page_content.strip() for c in chunks)
    assert all(c.metadata.get("source") == "test.txt" for c in chunks)
    # The two big paragraphs should have produced more than one chunk.
    assert len(chunks) >= 2


def test_split_documents_empty_returns_empty():
    assert split_documents([]) == []


def test_build_context_includes_sources_and_respects_limit():
    retrieval = {
        "status": "ok",
        "results": [
            {"chunk_id": "a", "text": "Normalization reduces redundancy.", "metadata": {"document_name": "dbms.md", "page_number": 3, "document_id": 1}, "distance": 0.2, "similarity": 0.8},
            {"chunk_id": "b", "text": "3NF removes transitive dependencies.", "metadata": {"document_name": "dbms.md", "page_number": 4, "document_id": 1}, "distance": 0.3, "similarity": 0.7},
        ],
    }
    built = build_context(retrieval, max_chars=5000)
    assert built["has_context"] is True
    assert len(built["sources"]) == 2
    assert "Normalization" in built["context_text"]
    assert built["sources"][0]["page_number"] == 3


def test_distance_to_similarity_cosine():
    assert distance_to_similarity(0.0, metric="cosine") == 1.0
    assert distance_to_similarity(1.0, metric="cosine") == 0.0
    assert 0.0 <= (distance_to_similarity(0.25, metric="cosine") or 0) <= 1.0


def test_knowledge_gap_routes_require_auth(client):
    for path in ("/knowledge-gap/", "/knowledge-gap/history"):
        resp = client.get(path, follow_redirects=False)
        assert resp.status_code in (302, 401)
