"""Job-document ingestion pipeline.

Existing ``JobDescription`` rows (saved from the Job Match pages) are
re-indexed into the persistent Chroma store under the job collection
(``RAG_JOB_COLLECTION_NAME``, default ``job_descriptions``). Each indexed job
keeps its ``job_id`` (the ``JobDescription`` primary key) plus useful metadata
(title, company/location when extractable, description snippet) so updates and
deletions can be handled by job id without duplicates.

Flow:

```
JobDescription row
    -> load_documents_from_text(raw_text)      # LangChain Document
    -> split_documents(...)                     # RecursiveCharacterTextSplitter
    -> metadata: job_id, job_title, company, ...
    -> store.delete(where={"job_id": ...})      # remove stale vectors on update
    -> store.add_documents(chunks, ids=...)     # Chroma embeds via embedding_function
```

Repeated indexing of the same job is safe: the old vectors for the job are
deleted before new ones are added, and document ids are derived from the job id.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from flask import current_app
from langchain_chroma import Chroma

from app.models.job_description import JobDescription
from app.rag.config import get_rag_config
from app.rag.document_loader import load_documents_from_text
from app.rag.embeddings import get_embeddings
from app.rag.exceptions import DocumentIngestionError
from app.rag.text_splitter import build_splitter
from app.rag.vector_store import get_store

logger = logging.getLogger(__name__)

_COMPANY_RE = re.compile(r"(?:at|with|for|from)\s+([A-Za-z][\w&.,+\-]{2,60})")


def get_job_store(app=None) -> Chroma:
    """Return the Chroma store used for job descriptions (LangChain Chroma)."""
    app = app or current_app
    cfg = get_rag_config(app)
    return get_store(
        cfg.get("RAG_VECTOR_STORE_PATH"),
        cfg.get("RAG_JOB_COLLECTION_NAME", "job_descriptions"),
        embedding_function=get_embeddings(cfg.get("RAG_EMBEDDING_MODEL")),
        distance_metric=cfg.get("RAG_DISTANCE_METRIC", "cosine"),
    )


def extract_job_metadata(job: JobDescription, text: str) -> dict[str, Any]:
    """Best-effort extraction of job metadata for the vector store.

    ``job_id``/``job_title`` are authoritative; ``company``/``location``/
    ``description_snippet`` are heuristics and stay empty when nothing
    extractable is found (we never invent data).
    """
    title = (getattr(job, "title", "") or "").strip()
    if not title:
        first_line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
        title = first_line[:255]
    company = ""
    m = _COMPANY_RE.search(text or "")
    if m:
        company = m.group(1).strip().strip(".,;:")[:100]
    return {
        "job_id": int(job.id),
        "job_title": title,
        "company": company,
        "description_snippet": (text or "").strip()[:500],
    }


def index_job_description(job: JobDescription, app=None, **kwargs) -> dict[str, Any]:
    """Index (or re-index) a single ``JobDescription`` into the job vector store.

    Idempotent: existing vectors for the job are removed first so repeated
    indexing does not create duplicates.
    """
    app = app or current_app
    cfg = get_rag_config(app)
    store = get_job_store(app)
    text = (job.raw_text or "").strip()
    if not text:
        raise DocumentIngestionError(f"Job description {job.id} has no text to index.")

    docs = load_documents_from_text(text, source=f"job_description:{job.id}")
    chunks = build_splitter(
        chunk_size=int(cfg.get("RAG_CHUNK_SIZE", 800)),
        chunk_overlap=int(cfg.get("RAG_CHUNK_OVERLAP", 150)),
    ).split_documents(docs)
    chunks = [c for c in chunks if (c.page_content or "").strip()]
    if not chunks:
        raise DocumentIngestionError(f"Job description {job.id} has no indexable text.")

    meta = extract_job_metadata(job, text)
    for i, chunk in enumerate(chunks):
        chunk.metadata.update({**meta, "document_id": job.id, "chunk_index": i, "collection": "jobs"})

    # Update: remove stale vectors for this job, then add the new chunks.
    store.delete(where={"job_id": job.id})
    ids = [f"job_{job.id}_{i}" for i in range(len(chunks))]
    store.add_documents(documents=chunks, ids=ids)
    return {"job_id": job.id, "chunks": len(chunks), "ids": ids}


def index_all_jobs(app=None) -> dict[str, Any]:
    """Index every saved ``JobDescription`` row (safe to run repeatedly)."""
    results = []
    for job in JobDescription.query.all():
        try:
            results.append(index_job_description(job, app))
        except Exception as e:  # noqa: BLE001 - keep indexing the rest of the jobs
            logger.warning("Failed to index job %s: %s", job.id, e)
    return {"indexed": len(results), "job_ids": [r["job_id"] for r in results]}
