"""Turn uploaded files into text sections, then into overlapping chunks with metadata."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import asdict, dataclass
from pathlib import PurePath

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}


class IngestError(ValueError):
    """Raised for files we cannot or will not ingest."""


@dataclass
class Section:
    """A contiguous run of text with location metadata (a PDF page, a Markdown heading)."""

    text: str
    page: int | None = None
    section: str | None = None


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    text: str
    page: int | None = None
    section: str | None = None
    position: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        return cls(**data)


def extension_of(filename: str) -> str:
    return PurePath(filename).suffix.lower()


def doc_id_for(content: bytes) -> str:
    """Content hash, so re-uploading the same file replaces it instead of duplicating it."""
    return hashlib.sha256(content).hexdigest()[:12]


def _decode_text(content: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def _read_pdf(content: bytes) -> list[Section]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise IngestError("Encrypted PDFs are not supported.")
        sections = []
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                sections.append(Section(text=text, page=number))
        return sections
    except PdfReadError as exc:
        raise IngestError(f"Could not read PDF: {exc}") from exc


def _read_docx(content: bytes) -> list[Section]:
    import docx

    try:
        document = docx.Document(io.BytesIO(content))
    except Exception as exc:  # python-docx raises several unrelated types for bad files
        raise IngestError(f"Could not read DOCX: {exc}") from exc

    sections: list[Section] = []
    heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            sections.append(Section(text="\n".join(buffer), section=heading))
            buffer.clear()

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower() if paragraph.style is not None else ""
        if style.startswith("heading") or style == "title":
            flush()
            heading = text
        else:
            buffer.append(text)
    flush()
    for table in document.tables:
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        if rows:
            sections.append(Section(text="\n".join(rows), section="Table"))
    return sections


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def _read_markdown(text: str) -> list[Section]:
    sections: list[Section] = []
    heading: str | None = None
    buffer: list[str] = []
    for line in text.splitlines():
        match = _MD_HEADING.match(line)
        if match:
            if "".join(buffer).strip():
                sections.append(Section(text="\n".join(buffer), section=heading))
            buffer = []
            heading = match.group(2)
        else:
            buffer.append(line)
    if "".join(buffer).strip():
        sections.append(Section(text="\n".join(buffer), section=heading))
    return sections


def extract_sections(filename: str, content: bytes) -> list[Section]:
    ext = extension_of(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise IngestError(f"Unsupported file type '{ext or filename}'. Allowed: {allowed}.")
    if ext == ".pdf":
        sections = _read_pdf(content)
    elif ext == ".docx":
        sections = _read_docx(content)
    elif ext in {".md", ".markdown"}:
        sections = _read_markdown(_decode_text(content))
    else:
        sections = [Section(text=_decode_text(content))]
    sections = [s for s in sections if s.text.strip()]
    if not sections:
        raise IngestError(
            "No extractable text found (scanned PDFs need OCR, which is not built in)."
        )
    return sections


def _normalise_whitespace(text: str) -> str:
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split on word boundaries into windows of ~chunk_size characters that overlap by ~overlap.

    Chunks prefer to end at a sentence boundary when one falls in the last third of the window,
    so a cited chunk usually reads as complete sentences.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    text = _normalise_whitespace(text)
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            window = text[start:end]
            boundary = max(
                window.rfind(". "), window.rfind("? "), window.rfind("! "), window.rfind("\n")
            )
            if boundary >= chunk_size * 2 // 3:
                end = start + boundary + 1
            else:
                space = window.rfind(" ")
                if space > 0:
                    end = start + space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        # Do not start the next chunk in the middle of a word.
        while 0 < next_start < len(text) and not text[next_start - 1].isspace():
            next_start += 1
            if next_start >= end:
                next_start = end
                break
        start = next_start
    return chunks


def chunk_document(
    filename: str,
    content: bytes,
    chunk_size: int = 700,
    overlap: int = 120,
) -> list[Chunk]:
    doc_id = doc_id_for(content)
    source = PurePath(filename).name
    chunks: list[Chunk] = []
    for section in extract_sections(filename, content):
        for piece in split_text(section.text, chunk_size, overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:{len(chunks)}",
                    doc_id=doc_id,
                    source=source,
                    text=piece,
                    page=section.page,
                    section=section.section,
                    position=len(chunks),
                )
            )
    return chunks
