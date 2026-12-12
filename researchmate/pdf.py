"""Multi-PDF intake, title/section detection, and chunking for PaperCompare AI.

Uses PyMuPDF (pymupdf) to extract text page by page with accurate 1-based
page numbers, paper titles, academic section headings, and overlapping chunks
with rich citation metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pymupdf


class PDFProcessingError(Exception):
    """Base exception for all PDF extraction issues."""


class EmptyPDFError(PDFProcessingError):
    """Raised when the uploaded file is empty (0 bytes) or has 0 pages."""


class PasswordProtectedPDFError(PDFProcessingError):
    """Raised when the PDF is encrypted and requires a password."""


class InvalidPDFError(PDFProcessingError):
    """Raised when the file is not a valid PDF or has corrupted data."""


class ScannedPDFError(PDFProcessingError):
    """Raised when a PDF contains only scanned images or textless pages."""


CANONICAL_SECTIONS = {
    "abstract",
    "introduction",
    "background",
    "preliminaries",
    "related work",
    "literature review",
    "methodology",
    "method",
    "methods",
    "approach",
    "proposed method",
    "proposed approach",
    "model",
    "model architecture",
    "architecture",
    "framework",
    "problem formulation",
    "training",
    "inference",
    "experiments",
    "experimental setup",
    "experimental settings",
    "experimental results",
    "evaluation",
    "results",
    "results and discussion",
    "empirical results",
    "ablation",
    "ablation study",
    "ablations",
    "analysis",
    "discussion",
    "limitations",
    "ethical considerations",
    "broader impact",
    "conclusion",
    "conclusions",
    "conclusion and future work",
    "future work",
    "acknowledgments",
    "acknowledgements",
    "references",
    "appendix",
}

_NUMBERED_HEADING_RE = re.compile(
    r"^(?:(?:\d{1,2}(?:\.\d{1,2}){0,2})|[IVX]{1,5})\.?\s+([A-Z][A-Za-z0-9\s,\-:&/()]{2,72})$"
)
_APPENDIX_HEADING_RE = re.compile(
    r"^(?:Appendix\s+[A-Z](?:\.\d+)?|[A-Z]\.(?:\d+\.)?\s+[A-Z][A-Za-z0-9\s,\-:&/()]{2,72})$"
)
_GENERIC_TITLE_RE = re.compile(
    r"^(untitled|microsoft word|latex|arxiv:|document|paper|draft|main\.pdf|.*?\.(pdf|tex|dvi|docx?))$",
    re.IGNORECASE,
)


@dataclass
class ExtractedPage:
    """Stores text extracted from a single PDF page with 1-based page numbering."""

    page_number: int
    text: str
    section_starts: List[str] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def char_count(self) -> int:
        return len(self.text)

    def __getitem__(self, item: str) -> Any:
        if hasattr(self, item):
            return getattr(self, item)
        raise KeyError(f"ExtractedPage has no attribute '{item}'")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_number": self.page_number,
            "text": self.text,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "section_starts": list(self.section_starts),
        }


@dataclass
class PaperChunk:
    """Represents an indexed text chunk with full citation metadata."""

    chunk_id: str
    doc_id: str
    paper_title: str
    page: int
    section: str
    text: str
    chunk_index: int = 0
    page_count: int = 0

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "paper_title": self.paper_title,
            "page": int(self.page),
            "section": self.section,
            "chunk_id": self.chunk_id,
            "chunk_index": int(self.chunk_index),
            "page_count": int(self.page_count),
        }


@dataclass
class ExtractedDocument:
    """Complete extracted representation of a single research PDF."""

    doc_id: str
    paper_title: str
    page_count: int
    pages: List[ExtractedPage]
    sections_detected: List[str] = field(default_factory=list)


def _read_pdf_bytes(pdf_input: Union[bytes, io.BytesIO, str], filename: str) -> bytes:
    """Resolve raw PDF bytes from bytes, BytesIO/UploadedFile, or filesystem path."""
    if isinstance(pdf_input, str):
        if not os.path.exists(pdf_input):
            raise InvalidPDFError(f"PDF file path '{pdf_input}' does not exist.")
        with open(pdf_input, "rb") as fh:
            pdf_bytes = fh.read()
    elif hasattr(pdf_input, "getvalue"):
        pdf_bytes = pdf_input.getvalue()
    elif isinstance(pdf_input, bytes):
        pdf_bytes = pdf_input
    elif hasattr(pdf_input, "read"):
        pdf_bytes = pdf_input.read()
    else:
        raise InvalidPDFError(f"'{filename}' could not be read. Please provide a valid PDF file.")

    if not pdf_bytes:
        raise EmptyPDFError(
            f"The uploaded file '{filename}' is empty (0 bytes). Please upload a valid research paper PDF."
        )
    return pdf_bytes


def detect_section_heading(line: str) -> Optional[str]:
    """Detect whether a single text line is an academic paper section heading.

    Returns the normalized section heading string if detected, else None.
    """
    clean = re.sub(r"\s+", " ", line).strip()
    if not clean or len(clean) < 3 or len(clean) > 85:
        return None

    # Ignore lines that look like sentences, URLs, emails, figure captions, or pure numbers
    lower = clean.lower()
    if (
        lower.startswith(("http://", "https://", "arxiv:", "figure ", "fig. ", "table ", "algorithm "))
        or "@" in clean
        or clean.endswith((".", ",", ";", ":"))
        or sum(c.isdigit() for c in clean) > len(clean) * 0.45
    ):
        return None

    # Exact canonical heading (e.g. "Abstract", "ABSTRACT", "Related Work")
    stripped_colon = clean.rstrip(":").strip()
    if stripped_colon[0].isupper() and stripped_colon.lower() in CANONICAL_SECTIONS:
        return stripped_colon.title() if stripped_colon.isupper() else stripped_colon

    # Numbered academic heading (e.g. "1 Introduction", "3.2 Retrieval Strategy", "IV. Experiments")
    m_num = _NUMBERED_HEADING_RE.match(clean)
    if m_num:
        heading_body = m_num.group(1).strip()
        # Reject short numeric citations or table indices
        if len(heading_body) >= 3 and not heading_body.isdigit():
            return clean

    # Appendix headings (e.g. "Appendix A", "A.1 Hyperparameters")
    if _APPENDIX_HEADING_RE.match(clean):
        return clean

    return None


def _extract_title_from_first_page(doc: pymupdf.Document) -> Optional[str]:
    """Extract paper title from page 1 using largest horizontal text spans."""
    if doc.page_count == 0:
        return None

    page = doc[0]
    try:
        text_dict = page.get_text("dict")
    except Exception:
        text_dict = None

    if text_dict and "blocks" in text_dict:
        candidates: List[Tuple[float, float, str]] = []
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                # Skip vertical rotated text (such as arXiv side watermarks)
                direction = line.get("dir", (1, 0))
                if abs(direction[0]) < 0.8:
                    continue
                spans = line.get("spans", [])
                if not spans:
                    continue
                line_text = "".join(s.get("text", "") for s in spans).strip()
                if not line_text or "arxiv:" in line_text.lower():
                    continue
                max_size = max(float(s.get("size", 0.0)) for s in spans)
                y0 = float(line.get("bbox", (0, 0, 0, 0))[1])
                # Only consider top 55% of first page for title
                if y0 < page.rect.height * 0.55 and max_size >= 11.0:
                    candidates.append((max_size, y0, line_text))

        if candidates:
            top_size = max(c[0] for c in candidates)
            # Group lines close to the largest font size (handles multi-line titles)
            title_lines = [
                text
                for size, y0, text in sorted(candidates, key=lambda x: x[1])
                if size >= top_size - 1.5
            ]
            joined = re.sub(r"\s+", " ", " ".join(title_lines)).strip()
            if 6 <= len(joined) <= 220 and not _GENERIC_TITLE_RE.match(joined):
                return joined

    # Fallback: first reasonable non-arXiv line on page 1
    plain_lines = [ln.strip() for ln in (page.get_text() or "").splitlines() if ln.strip()]
    for ln in plain_lines[:10]:
        if "arxiv:" in ln.lower() or len(ln) < 8:
            continue
        if not _GENERIC_TITLE_RE.match(ln):
            return ln[:200]
    return None


def extract_paper_title(doc: pymupdf.Document, filename: str) -> str:
    """Resolve the paper's title from first-page typography or PDF metadata."""
    meta_title = ""
    try:
        raw_meta = (doc.metadata or {}).get("title") or ""
        meta_title = re.sub(r"\s+", " ", raw_meta).strip()
    except Exception:
        meta_title = ""

    if meta_title and 8 <= len(meta_title) <= 220 and not _GENERIC_TITLE_RE.match(meta_title):
        return meta_title

    first_page_title = _extract_title_from_first_page(doc)
    if first_page_title:
        return first_page_title

    stem = os.path.splitext(os.path.basename(filename))[0]
    return stem.replace("_", " ").replace("-", " ").strip() or filename


DEFAULT_CHUNK_SIZE = 1600
DEFAULT_CHUNK_OVERLAP = 200


def clean_extracted_page_text(raw_text: str) -> str:
    """Normalize PDF page text by removing repeated whitespace and lone page-number artifacts."""
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    cleaned_lines: List[str] = []
    for line in text.splitlines():
        # Collapse runs of spaces/tabs inside a line while keeping line boundaries for heading detection
        normalized = re.sub(r"[ \t\f\v]+", " ", line).strip()
        # Drop isolated page numbers (e.g., "1", "12") on standalone lines
        if normalized and normalized.isdigit() and len(normalized) <= 3:
            continue
        cleaned_lines.append(normalized)
    joined = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive newlines down to paragraph break
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def extract_document_from_pdf(
    pdf_input: Union[bytes, io.BytesIO, str],
    filename: str = "document.pdf",
) -> ExtractedDocument:
    """Extract pages, title, and section headings from a single PDF using PyMuPDF."""
    doc_id = os.path.basename(filename) or "document.pdf"
    pdf_bytes = _read_pdf_bytes(pdf_input, doc_id)

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except pymupdf.EmptyFileError as exc:
        raise EmptyPDFError(
            f"The file '{doc_id}' contains no PDF data. Please upload a valid PDF document."
        ) from exc
    except pymupdf.FileDataError as exc:
        raise InvalidPDFError(
            f"Could not read '{doc_id}' as a PDF. The file may be corrupted, incomplete, or not a PDF."
        ) from exc
    except Exception as exc:
        raise InvalidPDFError(f"Could not open '{doc_id}': {exc}") from exc

    try:
        if doc.is_encrypted or doc.needs_pass:
            raise PasswordProtectedPDFError(
                f"'{doc_id}' is password-protected or encrypted. "
                "Please remove the password or export an unencrypted copy and try again."
            )

        if doc.page_count == 0 or len(doc) == 0:
            raise EmptyPDFError(
                f"The PDF '{doc_id}' contains 0 pages. Please upload a document with at least one page."
            )

        paper_title = extract_paper_title(doc, doc_id)
        extracted_pages: List[ExtractedPage] = []
        sections_detected: List[str] = []
        total_text_length = 0

        for page_index in range(doc.page_count):
            page = doc[page_index]
            page_number = page_index + 1  # 1-based page number
            try:
                raw_page_text = page.get_text() or ""
            except Exception:
                raw_page_text = ""

            page_text = clean_extracted_page_text(raw_page_text)

            page_sections: List[str] = []
            for line in page_text.splitlines():
                heading = detect_section_heading(line)
                if heading:
                    page_sections.append(heading)
                    if heading not in sections_detected:
                        sections_detected.append(heading)

            extracted_pages.append(
                ExtractedPage(
                    page_number=page_number,
                    text=page_text,
                    section_starts=page_sections,
                )
            )
            total_text_length += len(page_text.strip())

        if total_text_length == 0:
            raise ScannedPDFError(
                f"No readable digital text could be extracted from '{doc_id}'. "
                "It appears to be a scanned or image-only PDF without selectable text."
            )

        return ExtractedDocument(
            doc_id=doc_id,
            paper_title=paper_title,
            page_count=doc.page_count,
            pages=extracted_pages,
            sections_detected=sections_detected,
        )
    finally:
        doc.close()


def extract_pages_from_pdf(
    pdf_input: Union[bytes, io.BytesIO, str],
    filename: str = "document.pdf",
) -> List[ExtractedPage]:
    """Backward-compatible helper returning 1-based ExtractedPage objects."""
    return extract_document_from_pdf(pdf_input, filename=filename).pages


def extract_multiple_pdfs(
    files: Sequence[Union[Tuple[str, Union[bytes, io.BytesIO, str]], Any]],
) -> List[ExtractedDocument]:
    """Process multiple PDF files in a single ingestion batch.

    Accepts either:
    - sequence of `(filename, bytes_or_stream_or_path)` tuples
    - sequence of file-like objects with `.name` (e.g., Streamlit UploadedFile)
    - sequence of filesystem path strings
    """
    documents: List[ExtractedDocument] = []
    seen_ids: Dict[str, int] = {}

    for item in files:
        if isinstance(item, tuple) and len(item) == 2:
            raw_name, payload = item
        elif isinstance(item, str):
            raw_name, payload = os.path.basename(item), item
        elif hasattr(item, "name"):
            raw_name, payload = os.path.basename(item.name), item
        else:
            raise InvalidPDFError("Unsupported PDF input item in batch ingestion.")

        base_id = os.path.basename(raw_name) or "document.pdf"
        if base_id in seen_ids:
            seen_ids[base_id] += 1
            stem, ext = os.path.splitext(base_id)
            doc_id = f"{stem}_{seen_ids[base_id]}{ext}"
        else:
            seen_ids[base_id] = 1
            doc_id = base_id

        extracted = extract_document_from_pdf(payload, filename=doc_id)
        extracted.doc_id = doc_id
        documents.append(extracted)

    return documents


def _split_text_with_overlap(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """Split text along natural breakpoints with overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = start + chunk_size
        if end >= text_len:
            tail = cleaned[start:].strip()
            if tail:
                chunks.append(tail)
            break

        breakpoint_pos = -1
        for sep in ["\n\n", "\n", ". ", " "]:
            pos = cleaned.rfind(sep, start + min(chunk_overlap, chunk_size // 2), end)
            if pos != -1 and pos > start:
                breakpoint_pos = pos + len(sep)
                break

        if breakpoint_pos == -1 or breakpoint_pos <= start:
            breakpoint_pos = end

        piece = cleaned[start:breakpoint_pos].strip()
        if piece:
            chunks.append(piece)

        next_start = max(start + 1, breakpoint_pos - chunk_overlap)
        if next_start <= start:
            next_start = breakpoint_pos
        start = next_start

    return chunks


def _segment_page_by_sections(
    page_text: str,
    initial_section: str,
) -> Tuple[List[Tuple[str, str]], str]:
    """Split a single page's text into `(section_name, segment_text)` pairs."""
    segments: List[Tuple[str, str]] = []
    current_section = initial_section
    buffer: List[str] = []

    for line in page_text.splitlines():
        heading = detect_section_heading(line)
        if heading:
            if buffer:
                seg_text = "\n".join(buffer).strip()
                if seg_text:
                    segments.append((current_section, seg_text))
                buffer = []
            current_section = heading
            buffer.append(line)
        else:
            buffer.append(line)

    if buffer:
        seg_text = "\n".join(buffer).strip()
        if seg_text:
            segments.append((current_section, seg_text))

    return segments, current_section


def chunk_extracted_document(
    document: ExtractedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[PaperChunk]:
    """Split an ExtractedDocument into overlapping section-aware PaperChunk objects."""
    chunks: List[PaperChunk] = []
    seen_chunk_ids = set()
    active_section = "Front Matter"
    chunk_index = 0

    for page in document.pages:
        if not page.text or not page.text.strip():
            continue

        segments, active_section = _segment_page_by_sections(page.text, active_section)
        for section_name, segment_text in segments:
            pieces = _split_text_with_overlap(
                segment_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for piece in pieces:
                chunk_id = f"{document.doc_id}::p{page.page_number}::c{chunk_index}"
                if chunk_id in seen_chunk_ids:
                    continue
                seen_chunk_ids.add(chunk_id)
                chunks.append(
                    PaperChunk(
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        paper_title=document.paper_title,
                        page=page.page_number,
                        section=section_name,
                        text=piece,
                        chunk_index=chunk_index,
                        page_count=document.page_count,
                    )
                )
                chunk_index += 1

    return chunks
