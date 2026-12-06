"""Section-aware chunking for the Knowledge Gap Detector.

Chunks are built from meaningful sections (skills, experience, projects,
education, ...), not arbitrary character windows. Each chunk keeps the full
provenance needed by the report: document id/name/type, PDF page number,
section heading and a stable chunk id. A section that is already short stays
intact; long sections are split with the existing
``RecursiveCharacterTextSplitter`` (never across unrelated sections).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.knowledge_gap.extraction import ExtractedUnit
from app.knowledge_gap.preprocessing import clean_document_text, split_sections
from app.rag.text_splitter import build_splitter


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
            if not body:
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
