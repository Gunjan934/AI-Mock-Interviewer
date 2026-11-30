"""Knowledge base management and RAG ingestion/search service (Phase 6).

Built on LangChain: ``load_documents`` (PyPDFLoader/TextLoader/...),
``split_documents`` (RecursiveCharacterTextSplitter), ``get_embeddings``
(HuggingFaceEmbeddings) and the persistent Chroma ``store`` (langchain_chroma.Chroma).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from flask import current_app
from langchain.schema import Document
from werkzeug.utils import secure_filename

from app.extensions import db
from app.models.knowledge import (
    KnowledgeDocument,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_PROCESSING,
)
from app.rag.config import get_rag_config
from app.rag.document_loader import detect_file_type, load_documents
from app.rag.embeddings import get_embeddings
from app.rag.exceptions import DocumentIngestionError, EmbeddingError, VectorStoreError
from app.rag.retriever import retrieve
from app.rag.text_cleaner import clean_text
from app.rag.text_splitter import build_splitter
from app.rag.vector_store import get_store, where_and

logger = logging.getLogger(__name__)

ALLOWED_RAG_EXTENSIONS = {"pdf", "txt", "md", "markdown"}


def _upload_dir(app=None) -> Path:
    app = app or current_app
    path = Path(app.config.get("RAG_UPLOAD_FOLDER") or (Path(app.config.get("UPLOAD_FOLDER", "uploads")) / "knowledge"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def validate_upload(filename: str, file_size: int, mime_type: str | None = None) -> tuple[bool, str, str]:
    safe = secure_filename(filename or "")
    ext = Path(safe).suffix.lower().lstrip(".")
    if ext == "markdown":
        ext = "md"
    if ext not in ALLOWED_RAG_EXTENSIONS:
        return False, ext, f"Unsupported file type '.{ext or 'unknown'}'. Allowed: PDF, TXT, Markdown."
    max_len = int((current_app.config.get("MAX_CONTENT_LENGTH") if current_app else 5 * 1024 * 1024) or (5 * 1024 * 1024))
    if file_size > max_len:
        return False, ext, f"File is too large (max {max_len // (1024 * 1024)} MB)."
    # basic MIME sanity (best-effort)
    mt = (mime_type or "").lower()
    if ext == "pdf" and mt and "pdf" not in mt and mt != "application/octet-stream":
        return False, ext, "MIME type does not match PDF."
    return True, ext, ""


def create_document(user_id: int, file_storage, collection: str = "default") -> KnowledgeDocument:
    filename = secure_filename(getattr(file_storage, "filename", "") or "")
    if not filename:
        raise DocumentIngestionError("No file selected.")
    # determine size
    try:
        file_storage.stream.seek(0, os.SEEK_END)
        size = int(file_storage.stream.tell())
        file_storage.stream.seek(0)
    except Exception:
        data = file_storage.read()
        size = len(data or b"")
        file_storage.stream = None
    ok, ext, err = validate_upload(filename, size, getattr(file_storage, "mimetype", None))
    if not ok:
        raise DocumentIngestionError(err)

    stored = f"{uuid4().hex}_{filename}"
    dest = _upload_dir() / stored
    if file_storage.stream is not None:
        try:
            file_storage.stream.seek(0)
            file_storage.save(dest)
        except Exception:
            file_storage.save(str(dest))
    else:
        # already read
        with open(dest, "wb") as f:
            f.write(data or b"")
        size = dest.stat().st_size

    doc = KnowledgeDocument(
        user_id=user_id,
        filename=stored,
        original_filename=filename,
        file_type=ext,
        file_size=size,
        mime_type=(getattr(file_storage, "mimetype", "") or "")[:128],
        collection=(collection or "default")[:128],
        processing_status=STATUS_PENDING,
        total_pages=0,
        total_chunks=0,
        embedding_model="",
        error_message="",
    )
    db.session.add(doc)
    db.session.commit()
    return doc


def process_document(doc_id: int, user_id: int | None = None, app=None) -> KnowledgeDocument:
    """Load a document, split it, embed it and add it to the vector store.

    The steps use LangChain components directly:
    ``load_documents`` -> ``build_splitter``/``split_documents`` ->
    ``get_embeddings`` (embedded inside Chroma on ``add_documents``).
    """
    app = app or current_app
    q = KnowledgeDocument.query.filter_by(id=doc_id)
    if user_id is not None:
        q = q.filter_by(user_id=user_id)
    doc = q.first()
    if not doc:
        raise DocumentIngestionError("Document not found.")
    cfg = get_rag_config(app)
    doc.processing_status = STATUS_PROCESSING
    doc.error_message = ""
    db.session.commit()

    path = _upload_dir(app) / doc.filename
    try:
        # 1) Load: LangChain loader returns Documents with page_content + metadata.
        loaded = load_documents(path, file_type=doc.file_type, mime_type=doc.mime_type)
        # 2) Clean (keeps newlines so the splitter can use paragraph boundaries).
        loaded = [Document(page_content=clean_text(d.page_content), metadata=dict(d.metadata or {})) for d in loaded]
        # 3) Split: RecursiveCharacterTextSplitter (configurable size/overlap).
        splitter = build_splitter(int(cfg.get("RAG_CHUNK_SIZE", 800)), int(cfg.get("RAG_CHUNK_OVERLAP", 150)))
        chunks = splitter.split_documents(loaded)
        chunks = [c for c in chunks if (c.page_content or "").strip()]
        if not chunks:
            raise DocumentIngestionError("No extractable/indexable text found in document.")
        # 4) Enrich metadata: user ownership + document identity for retrieval.
        for i, c in enumerate(chunks):
            c.metadata.update({
                "user_id": doc.user_id,
                "document_id": doc.id,
                "document_name": doc.original_filename,
                "collection": doc.collection or "default",
                "file_type": doc.file_type,
                "chunk_index": i,
            })
        # 5) Embed + 6) index: Chroma embeds texts via the configured
        # embedding function when documents are added.
        embeddings = get_embeddings(cfg.get("RAG_EMBEDDING_MODEL"))
        store = get_store(
            cfg.get("RAG_VECTOR_STORE_PATH"),
            cfg.get("RAG_COLLECTION_NAME", "interview_knowledge"),
            embedding_function=embeddings,
            distance_metric=cfg.get("RAG_DISTANCE_METRIC", "cosine"),
        )
        # ensure clean replacement on reprocess
        store.delete(where=where_and({"document_id": doc.id}, {"user_id": doc.user_id}))
        ids = [f"{doc.id}_{i}" for i in range(len(chunks))]
        store.add_documents(documents=chunks, ids=ids)
        if store_count_documents(store) == 0:
            raise EmbeddingError("Embedding generation produced empty vectors.")

        doc.processing_status = STATUS_COMPLETED
        doc.total_pages = int(max((d.metadata.get("page") or 0 for d in loaded), default=0) + 1)
        doc.total_chunks = len(chunks)
        doc.embedding_model = cfg.get("RAG_EMBEDDING_MODEL") or ""
        db.session.commit()
        return doc
    except Exception as e:
        logger.exception("RAG document processing failed for doc_id=%s", doc.id)
        try:
            # best-effort cleanup of partial vectors on failure
            store = get_store(
                cfg.get("RAG_VECTOR_STORE_PATH"),
                cfg.get("RAG_COLLECTION_NAME", "interview_knowledge"),
                embedding_function=get_embeddings(cfg.get("RAG_EMBEDDING_MODEL")),
            )
            store.delete(where=where_and({"document_id": doc.id}, {"user_id": doc.user_id}))
        except Exception:
            pass
        doc.processing_status = STATUS_FAILED
        doc.error_message = str(e)[:2000]
        db.session.commit()
        raise


def store_count_documents(store) -> int:
    """Return the number of documents in a Chroma store (used to detect empty indexes)."""
    try:
        return int(store._collection.count())  # type: ignore[union-attr]
    except Exception:
        return 0


def delete_document(doc_id: int, user_id: int, app=None) -> bool:
    app = app or current_app
    doc = KnowledgeDocument.query.filter_by(id=doc_id, user_id=user_id).first()
    if not doc:
        return False
    cfg = get_rag_config(app)
    try:
        store = get_store(
            cfg.get("RAG_VECTOR_STORE_PATH"),
            cfg.get("RAG_COLLECTION_NAME", "interview_knowledge"),
            embedding_function=get_embeddings(cfg.get("RAG_EMBEDDING_MODEL")),
        )
        # removes the stale vector entries for this document (deleted jobs/docs
        # must disappear from the index, not leave ghosts behind).
        store.delete(where=where_and({"document_id": doc.id}, {"user_id": doc.user_id}))
    except Exception as e:
        logger.warning("Failed to delete vectors for doc_id=%s: %s", doc.id, e)
    try:
        path = _upload_dir(app) / doc.filename
        if path.exists():
            path.unlink()
    except Exception:
        pass
    db.session.delete(doc)
    db.session.commit()
    return True


def search_knowledge(query: str, *, user_id: int, collection: str | None = None, top_k: int | None = None, app=None) -> dict[str, Any]:
    cfg = get_rag_config(app)
    return retrieve(query, user_id=user_id, collection=collection, top_k=top_k, config=cfg)
