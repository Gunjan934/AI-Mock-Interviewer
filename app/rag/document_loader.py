"""Document loading with LangChain document loaders.

Each public function returns ``list[langchain.schema.Document]``. A LangChain
``Document`` has two pieces of data:

* ``page_content`` — the text extracted from the file (what the loaders produce).
* ``metadata`` — a dict of context about the text (file name, page number,
  source id, ...). LangChain splitters and retrievers propagate metadata, so
  values attached here survive into the vector store and into retrieved results.

The loaders call ``load()`` (eager loading): the whole file is read and all
``Document`` objects are returned at once. LangChain also offers
``lazy_load()``, which yields ``Document``s one at a time — useful for streaming
very large files; the pipeline here reads small files, so ``load()`` is enough.
"""
from __future__ import annotations

from pathlib import Path

from langchain.schema import Document
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader

from app.rag.exceptions import DocumentIngestionError


def detect_file_type(filename: str, mime_type: str | None = None) -> str:
    """Best-effort file-type detection from the file name and MIME type."""
    ext = Path(filename or "").suffix.lower().lstrip(".")
    mime = (mime_type or "").lower()
    if ext == "pdf" or "pdf" in mime:
        return "pdf"
    if ext in {"txt", "text"} or mime == "text/plain":
        return "txt"
    if ext in {"md", "markdown"} or "markdown" in mime:
        return "md"
    if ext == "docx" or "wordprocessingml" in mime:
        return "docx"
    return ext or "unknown"


def load_documents(
    path: str | Path,
    file_type: str | None = None,
    mime_type: str | None = None,
) -> list[Document]:
    """Load a file into a list of LangChain ``Document`` objects.

    Raises ``DocumentIngestionError`` for missing files, unsupported types or
    files whose text cannot be extracted.
    """
    p = Path(path)
    if not p.exists():
        raise DocumentIngestionError(f"File not found: {p}")
    ftype = (file_type or detect_file_type(p.name, mime_type)).lower()
    if ftype == "pdf":
        return _load_with(PyPDFLoader(p))
    if ftype in {"txt", "text", "md", "markdown"}:
        return _load_with(TextLoader(p))
    if ftype == "docx":
        return _load_with(Docx2txtLoader(p))
    raise DocumentIngestionError(f"Unsupported file type: {ftype}")


def load_documents_from_text(text: str, source: str = "document") -> list[Document]:
    """Build a single ``Document`` from in-memory text.

    Used for text that lives in the database (e.g. ``JobDescription.raw_text``)
    rather than in an uploaded file, so the same splitter/store pipeline is
    used downstream.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        raise DocumentIngestionError("Document text is empty.")
    return [Document(page_content=cleaned, metadata={"source": source})]


def _load_with(loader) -> list[Document]:
    """Call a LangChain loader and return only its non-empty Documents."""
    try:
        docs = loader.load()
    except Exception as e:
        raise DocumentIngestionError(f"Failed to load document: {e}") from e
    if not any((d.page_content or "").strip() for d in docs):
        raise DocumentIngestionError(
            f"No extractable text found in {getattr(loader, 'file_path', 'the file')}."
        )
    return [d for d in docs if (d.page_content or "").strip()]
