"""Section-aware chunking for the Knowledge Gap Detector.

Chunks are built from meaningful sections (skills, experience, projects,
education, ...), not arbitrary character windows. Each chunk keeps the full
provenance needed by the report: document id/name/type, PDF page number,
section heading and a stable chunk id. A section that is already short stays
intact; long sections are split with the existing
``RecursiveCharacterTextSplitter`` (never across unrelated sections).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.knowledge_gap.extraction import ExtractedUnit
from app.knowledge_gap.preprocessing import clean_document_text, split_sections
from app.rag.text_splitter import build_splitter

# Contact/header material is never useful evidence. It stays in the page
# viewer (GapPage) but is not embedded, so it can never be retrieved as
# "evidence found" for a skill.
_CONTACT_RE = re.compile(
    r"(@\S+\.\w{2,}|https?://\S+|www\.\S+|linkedin\.com\S*|github\.com\S*|\+?\d[\d\s\-().]{7,}\d)",
    re.I,
)
_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_CONTACT_SECTIONS = {"contact", "contact information", "personal information"}


def is_low_signal(text: str, section: str | None = None) -> bool:
    """True for header/contact blocks and pure headings (not useful evidence)."""
    body = (text or "").strip()
    if not body:
        return True
    if (section or "").strip().lower() in _CONTACT_SECTIONS:
        return True
    words = _WORD_RE.findall(body)
    if len(words) < 4:
        return True  # a bare title / name
    lines = [ln for ln in body.splitlines() if ln.strip()]
    contact_lines = sum(1 for ln in lines if _CONTACT_RE.search(ln))
    if lines and contact_lines and contact_lines / len(lines) >= 0.5 and len(words) < 60:
        return True
    if _CONTACT_RE.search(body) and len(words) < 12:
        return True
    return False


@dataclass
class DocumentChunk:
    text: str
    metadata: dict = field(default_factory=dict)


def chunk_units(
    units: list[ExtractedUnit],
    *,
    document_id: int,
    document_name: str,
    document_type: str,
    user_id: int,
    analysis_id: int,
    collection: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Turn extracted units into section-aware chunks with metadata."""
    splitter = build_splitter(chunk_size, chunk_overlap)
    chunks: list[DocumentChunk] = []
    index = 0
    for unit in units:
        cleaned = clean_document_text(unit.text)
        if not cleaned.strip():
            continue
        blocks = split_sections(cleaned, default_section=unit.section)
        if not blocks:
            blocks = [(unit.section, cleaned)]
        for section, body in blocks:
            body = (body or "").strip()
            if not body or is_low_signal(body, section):
                continue
            pieces = _split_section(splitter, body)
            for piece in pieces:
                meta = {
                    "user_id": int(user_id),
                    "analysis_id": int(analysis_id),
                    "document_id": int(document_id),
                    "document_name": document_name,
                    "document_type": document_type,
                    "collection": collection,
                    "page_number": int(unit.page_number),
                    "section": (section or unit.section or "")[:255] or None,
                    "chunk_index": index,
                    "chunk_id": f"{analysis_id}_{document_id}_{index}",
                }
                if unit.metadata.get("printed_page_number"):
                    meta["printed_page_number"] = unit.metadata["printed_page_number"]
                chunks.append(DocumentChunk(text=piece, metadata=meta))
                index += 1
    return chunks


def _split_section(splitter, body: str) -> list[str]:
    from langchain.schema import Document

    docs = splitter.split_documents([Document(page_content=body, metadata={})])
    pieces = [(d.page_content or "").strip() for d in docs]
    pieces = [p for p in pieces if p]
    return pieces or [body]
