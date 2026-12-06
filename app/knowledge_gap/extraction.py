"""Document extraction with page and section provenance.

PDFs are loaded page by page (``PyPDFLoader``): every unit keeps the 1-based
PDF page number, so the report can point at the exact source page. DOCX files
are read with ``python-docx`` and grouped by heading; each group keeps its
heading as ``section`` and a stable 1-based position. Plain text / Markdown is
split on heading lines. Nothing is invented: when a page number is not
available from the file itself, the unit keeps the position produced by the
extractor (never a fabricated printed page number).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from app.rag.document_loader import detect_file_type as _detect_file_type
from app.rag.exceptions import DocumentIngestionError


@dataclass
class ExtractedUnit:
    """One page or section of an extracted document."""

    text: str
    page_number: int = 1
    section: str | None = None
    source_index: int | None = None
    metadata: dict = field(default_factory=dict)


_KNOWN_SECTION_TITLES = {
    "summary", "profile", "objective", "about me", "contact", "contact information",
    "skills", "technical skills", "core competencies", "technologies",
    "experience", "work experience", "professional experience", "employment",
    "projects", "personal projects", "academic projects", "project experience",
    "education", "certifications", "certificates", "achievements", "awards",
    "publications", "languages", "interests", "coursework", "relevant coursework",
    "responsibilities", "technical implementation", "implementation",
}


def detect_file_type(filename: str, mime_type: str | None = None) -> str:
    """Return ``pdf`` / ``docx`` / ``txt`` / ``md`` (or the raw extension)."""
    return _detect_file_type(filename, mime_type)


def extract_file(path: str | Path, file_type: str | None = None, mime_type: str | None = None) -> list[ExtractedUnit]:
    """Extract a file into page/section units.

    Raises ``DocumentIngestionError`` for missing files, unsupported types or
    files with no extractable text.
    """
    p = Path(path)
    if not p.exists():
        raise DocumentIngestionError(f"File not found: {p.name}")
    ftype = (file_type or detect_file_type(p.name, mime_type)).lower()
    if ftype == "pdf":
        return _extract_pdf(p)
    if ftype == "docx":
        return _extract_docx(p)
    if ftype in {"txt", "text", "md", "markdown"}:
        return _extract_text_file(p)
    raise DocumentIngestionError(f"Unsupported file type: {ftype}")


def extract_text(text: str, *, section: str | None = None) -> list[ExtractedUnit]:
    """Build a single unit from in-memory text (e.g. the pasted job description)."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise DocumentIngestionError("Document text is empty.")
    return [ExtractedUnit(text=cleaned, page_number=1, section=section or "Job description", source_index=0)]


def _extract_pdf(path: Path) -> list[ExtractedUnit]:
    from langchain_community.document_loaders import PyPDFLoader

    try:
        pages = PyPDFLoader(str(path)).load()
    except Exception as e:  # noqa: BLE001 - surface a clean error
        raise DocumentIngestionError(f"Failed to read PDF: {e}") from e
    units: list[ExtractedUnit] = []
    for doc in pages:
        text = (doc.page_content or "").strip()
        if not text:
            continue
        meta = dict(doc.metadata or {})
        try:
            src_index = int(meta.get("page"))
        except (TypeError, ValueError):
            src_index = None
        page_number = (src_index + 1) if src_index is not None else len(units) + 1
        printed = meta.get("page_label")
        units.append(ExtractedUnit(
            text=text,
            page_number=page_number,
            section=_first_heading(text),
            source_index=src_index,
            metadata={"printed_page_number": str(printed) if printed not in (None, "", []) else None},
        ))
    if not units:
        raise DocumentIngestionError(
            "No extractable text found in the PDF. If it is scanned/image-only, OCR is required."
        )
    return units


def _extract_docx(path: Path) -> list[ExtractedUnit]:
    try:
        import docx
    except Exception as e:  # noqa: BLE001
        raise DocumentIngestionError(f"DOCX support is unavailable: {e}") from e
    try:
        document = docx.Document(str(path))
    except Exception as e:  # noqa: BLE001
        raise DocumentIngestionError(f"Failed to read DOCX: {e}") from e

    units: list[ExtractedUnit] = []
    section: str | None = None
    buffer: list[str] = []
    counter = 0

    def flush() -> None:
        nonlocal buffer, counter
        text = "\n".join(buffer).strip()
        if text:
            counter += 1
            units.append(ExtractedUnit(
                text=text, page_number=counter, section=section, source_index=counter - 1,
            ))
        buffer = []

    for para in document.paragraphs:
        text = (para.text or "").strip()
        if not text:
            continue
        style = (getattr(getattr(para, "style", None), "name", "") or "").lower()
        heading = (
            "heading" in style
            or style in {"title", "subtitle"}
            # Plain-paragraph headings are common in real resumes
            # ("Summary", "Technical Skills", "Projects:", ...).
            or (_heading_title(text) is not None and len(text) <= 80)
        )
        if heading:
            flush()
            section = text[:255]
            continue
        buffer.append(text)
    flush()
    # Tables often hold skills/education; keep their text too.
    for table in document.tables:
        rows = []
        for row in table.rows:
            cells = [((c.text or "").strip()) for c in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            counter += 1
            units.append(ExtractedUnit(
                text="\n".join(rows), page_number=counter, section=section or "Table",
                source_index=counter - 1,
            ))
    if not units:
        raise DocumentIngestionError("No extractable text found in the DOCX file.")
    return units


def _extract_text_file(path: Path) -> list[ExtractedUnit]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")
    if not text.strip():
        raise DocumentIngestionError("No extractable text found in the file.")
    return _split_by_headings(text)


def _split_by_headings(text: str) -> list[ExtractedUnit]:
    units: list[ExtractedUnit] = []
    section: str | None = None
    buffer: list[str] = []
    counter = 0

    def flush() -> None:
        nonlocal buffer, counter
        body = "\n".join(buffer).strip()
        if body:
            counter += 1
            units.append(ExtractedUnit(
                text=body, page_number=counter, section=section, source_index=counter - 1,
            ))
        buffer = []

    for line in text.splitlines():
        stripped = line.strip()
        heading = _heading_title(stripped)
        if heading:
            flush()
            section = heading[:255]
            continue
        buffer.append(line)
    flush()
    if not units:
        counter = 1
        units.append(ExtractedUnit(text=text.strip(), page_number=1, section=None, source_index=0))
    return units


def _heading_title(line: str) -> str | None:
    if not line or len(line) > 80:
        return None
    if line.startswith("#"):
        return line.lstrip("#").strip()[:255] or None
    low = line.lower().rstrip(":")
    if low in _KNOWN_SECTION_TITLES:
        return line.rstrip(":").strip()
    # A short standalone Title Case line ending with ":" is a section heading.
    if line.endswith(":") and len(line.split()) <= 6 and line[:1].isupper():
        return line.rstrip(":").strip()
    return None


def _first_heading(text: str) -> str | None:
    for line in (text or "").splitlines():
        title = _heading_title(line.strip())
        if title:
            return title[:255]
    return None
