import csv
import io
import os
import re
import shutil
import zipfile
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:  # pypdf is the maintained successor of PyPDF2.
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - only for environments without pypdf
    from PyPDF2 import PdfReader

import retrieval
from rag_config import RagSettings, get_settings


SUPPORTED_DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_DOCX_UNCOMPRESSED_SIZE = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_PDF_PAGES = 2_000
MAX_OCR_IMAGES_PER_PDF_PAGE = 10
TEXT_ENCODINGS = ("utf-8-sig", "cp1252")
STANDARD_TESSERACT_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)
SPLIT_SEPARATORS = ["\n\n", "\n", " ", ""]


class UploadProcessingError(ValueError):
    pass


@dataclass
class TextSegment:
    """A run of text that shares page/section metadata before chunking."""

    text: str
    page_number: int | None = None
    section: str | None = None
    extraction: str = "text"
    prechunked: bool = False


def _clean_text(value: str) -> str:
    value = value.replace("\x00", " ")
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

def resolve_tesseract_cmd() -> str | None:
    """TESSERACT_CMD, then PATH, then the standard Windows install folders."""
    configured = os.getenv("TESSERACT_CMD")
    if configured:
        return configured
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in STANDARD_TESSERACT_PATHS:
        if os.path.isfile(candidate):
            return candidate
    return None


def _configure_tesseract(pytesseract_module) -> str | None:
    command = resolve_tesseract_cmd()
    if command:
        pytesseract_module.pytesseract.tesseract_cmd = command
    return command


def _ocr_pil_image(image) -> str:
    """OCR one PIL image. Raises UploadProcessingError when OCR is unavailable."""
    import pytesseract

    _configure_tesseract(pytesseract)
    try:
        return pytesseract.image_to_string(
            image,
            timeout=30,
            lang=os.getenv("TESSERACT_LANG", "eng"),
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise UploadProcessingError(
            "OCR is unavailable. Install Tesseract OCR and ensure it is on PATH "
            "or set TESSERACT_CMD."
        ) from exc
    except RuntimeError as exc:
        raise UploadProcessingError("OCR could not read this image within the time limit.") from exc


def _extract_image(data: bytes, extension: str) -> str:
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
        import pytesseract  # noqa: F401  (import check for a clear error)

        with Image.open(io.BytesIO(data)) as image:
            expected_formats = {
                ".jpg": "JPEG",
                ".jpeg": "JPEG",
                ".png": "PNG",
                ".webp": "WEBP",
            }
            if image.format != expected_formats[extension]:
                raise UploadProcessingError("The image contents do not match the file extension.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise UploadProcessingError("The image dimensions exceed the processing limit.")
            image = ImageOps.exif_transpose(image).convert("RGB")
            text = _ocr_pil_image(image)
    except UploadProcessingError:
        raise
    except ImportError as exc:
        raise UploadProcessingError(
            "OCR dependencies are missing. Install Pillow and pytesseract."
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UploadProcessingError("The image is corrupted or could not be opened.") from exc

    if not _clean_text(text):
        raise UploadProcessingError("No readable text was found in the image.")
    return text


def _ocr_pdf_page(page) -> tuple[str, bool]:
    """OCR the images embedded in a PDF page (scanned PDFs store one per page).

    No page renderer (pdfium/poppler/MuPDF) is installed, so vector-only pages
    without embedded images cannot be OCRed. Returns (text, ocr_available).
    """
    try:
        from PIL import ImageOps
    except ImportError:
        return "", False
    texts = []
    try:
        images = list(page.images)[:MAX_OCR_IMAGES_PER_PDF_PAGE]
    except Exception:
        return "", True
    for image_file in images:
        try:
            image = image_file.image
            if image is None or image.width * image.height > MAX_IMAGE_PIXELS:
                continue
            image = ImageOps.exif_transpose(image).convert("RGB")
            texts.append(_ocr_pil_image(image))
        except UploadProcessingError as exc:
            if "unavailable" in str(exc):
                return "", False
            continue
        except Exception:
            continue
    return "\n".join(text for text in texts if text and text.strip()), True


# ---------------------------------------------------------------------------
# Section heading heuristics (PDF / TXT)
# ---------------------------------------------------------------------------

_NUMBERED_HEADING = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2})*\.?|[IVXLC]{1,6}\.|[A-Z]\.)\s+(?P<title>\S.*)$"
)
_MINOR_WORDS = {"a", "an", "and", "of", "the", "for", "in", "on", "to", "with", "or", "&", "at", "by"}


def is_heading_line(line: str) -> bool:
    """Heuristic: numbered title-case headings or short ALL-CAPS lines."""
    line = line.strip()
    if not (3 <= len(line) <= 80) or line.endswith((",", ";")):
        return False
    words = line.split()
    if len(words) > 10:
        return False
    match = _NUMBERED_HEADING.match(line)
    if match:
        # "III. Operational Metrics & Emergency Triage." - a short numbered
        # title may end with a period; a sentence-like list item will not pass
        # the capitalisation test below.
        title_words = [
            word for word in match.group("title").split()
            if word.lower() not in _MINOR_WORDS and any(ch.isalpha() for ch in word)
        ]
        if not title_words:
            return False
        capitalised = sum(1 for word in title_words if word[0].isupper())
        return capitalised / len(title_words) >= 0.6
    if line.endswith("."):
        return False
    letters = [ch for ch in line if ch.isalpha()]
    if len(letters) < 3:
        return False
    return all(ch.isupper() for ch in letters) and len(letters) >= len(line) * 0.5


def split_into_sections(
    text: str, current_section: str | None = None
) -> list[tuple[str | None, str]]:
    """Split text at heading lines. The heading stays in its section's body."""
    sections: list[tuple[str | None, str]] = []
    buffer: list[str] = []
    section = current_section
    for line in text.split("\n"):
        if is_heading_line(line):
            body = "\n".join(buffer).strip()
            if body:
                sections.append((section, body))
            buffer = []
            section = re.sub(r"\s+", " ", line.strip()).rstrip(" .:")
        buffer.append(line)
    body = "\n".join(buffer).strip()
    if body:
        sections.append((section, body))
    return sections


# ---------------------------------------------------------------------------
# Per-type extraction
# ---------------------------------------------------------------------------

def _open_pdf(data: bytes):
    if not data.startswith(b"%PDF-"):
        raise UploadProcessingError("The file is not a valid PDF.")
    reader = PdfReader(io.BytesIO(data), strict=False)
    if reader.is_encrypted:
        raise UploadProcessingError("Password-protected PDF files are not supported.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise UploadProcessingError("The PDF contains too many pages to process.")
    return reader


def _pdf_segments(data: bytes, settings: RagSettings) -> tuple[list[TextSegment], list[str]]:
    reader = _open_pdf(data)
    segments: list[TextSegment] = []
    full_text: list[str] = []
    section = None
    ocr_pages = 0
    needed_ocr = False
    ocr_available = True
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        extraction = "text"
        if len(re.sub(r"\s+", "", text)) < settings.ocr_min_chars:
            needed_ocr = True
            if ocr_available and ocr_pages < settings.pdf_ocr_max_pages:
                ocr_text, ocr_available = _ocr_pdf_page(page)
                if len(re.sub(r"\s+", "", ocr_text)) > len(re.sub(r"\s+", "", text)):
                    text = ocr_text
                    extraction = "ocr"
                    ocr_pages += 1
        cleaned = _clean_text(text)
        if not cleaned:
            continue
        full_text.append(f"[Page {page_number}]\n{cleaned}")
        for section, body in split_into_sections(cleaned, section):
            segments.append(TextSegment(body, page_number, section, extraction))
    if not segments and needed_ocr and not ocr_available:
        raise UploadProcessingError(
            "This PDF has no text layer (it looks scanned) and OCR is unavailable. "
            "Install Tesseract OCR and ensure it is on PATH or set TESSERACT_CMD."
        )
    return segments, full_text


def _check_docx_archive(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            if (
                len(members) > 1_000
                or sum(member.file_size for member in members) > MAX_DOCX_UNCOMPRESSED_SIZE
                or "[Content_Types].xml" not in archive.namelist()
                or "word/document.xml" not in archive.namelist()
            ):
                raise UploadProcessingError("The DOCX file is invalid or exceeds processing limits.")
    except zipfile.BadZipFile as exc:
        raise UploadProcessingError("The DOCX file is corrupted or invalid.") from exc


def _iter_docx_blocks(document):
    """Paragraphs and tables in body order."""
    if hasattr(document, "iter_inner_content"):
        yield from document.iter_inner_content()
        return
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            yield Paragraph(child, document)
        elif tag == "tbl":
            yield Table(child, document)


def _docx_heading(paragraph) -> bool:
    try:
        style_name = (paragraph.style.name or "") if paragraph.style is not None else ""
    except Exception:
        return False
    return style_name.lower().startswith("heading") or style_name.lower() == "title"


def _table_lines(table) -> list[str]:
    lines = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            value = cell.text.strip()
            # Merged cells repeat the same text; keep one copy.
            if cells and cells[-1] == value:
                continue
            cells.append(value)
        line = " | ".join(cells).strip()
        if line.strip(" |"):
            lines.append(line)
    return lines


def _docx_segments(data: bytes) -> tuple[list[TextSegment], list[str]]:
    _check_docx_archive(data)
    try:
        from docx import Document as WordDocument
        from docx.table import Table

        document = WordDocument(io.BytesIO(data))
        segments: list[TextSegment] = []
        all_lines: list[str] = []
        section = None
        buffer: list[str] = []

        def flush():
            body = _clean_text("\n".join(buffer))
            if body:
                segments.append(TextSegment(body, None, section))

        for block in _iter_docx_blocks(document):
            if isinstance(block, Table):
                lines = _table_lines(block)
                buffer.extend(lines)
                all_lines.extend(lines)
                continue
            text = block.text
            if _docx_heading(block) and text.strip():
                flush()
                buffer = []
                section = re.sub(r"\s+", " ", text.strip())
            buffer.append(text)
            all_lines.append(text)
        flush()
        return segments, ["\n".join(all_lines)]
    except UploadProcessingError:
        raise
    except Exception as exc:
        raise UploadProcessingError("The DOCX file could not be read.") from exc


def _decode_text(data: bytes, kind: str) -> str:
    for encoding in TEXT_ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UploadProcessingError(
        f"The {kind} file is not valid UTF-8 or Windows-1252 text."
    )


def _txt_segments(data: bytes) -> tuple[list[TextSegment], list[str]]:
    text = _clean_text(_decode_text(data, "text"))
    segments = [
        TextSegment(body, None, section)
        for section, body in split_into_sections(text)
    ]
    return segments, [text]


def _csv_segments(data: bytes, settings: RagSettings) -> tuple[list[TextSegment], list[str]]:
    text = _decode_text(data, "CSV")
    try:
        rows = [
            (line_number, " | ".join(cell.strip() for cell in row))
            for line_number, row in enumerate(csv.reader(io.StringIO(text)), start=1)
        ]
    except csv.Error as exc:
        raise UploadProcessingError("The CSV file could not be parsed.") from exc
    rows = [(number, line) for number, line in rows if line.strip(" |")]
    if not rows:
        return [], []
    full_text = ["\n".join(line for _, line in rows)]
    header_number, header = rows[0]
    data_rows = rows[1:]
    if not data_rows:
        return [TextSegment(header, None, f"Row {header_number}", prechunked=True)], full_text

    segments: list[TextSegment] = []
    budget = settings.chunk_size
    row_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max(50, budget - len(header) - 1),
        chunk_overlap=min(settings.chunk_overlap, max(0, budget - len(header) - 2) // 2),
        separators=[" | ", " ", ""],
    )
    group: list[tuple[int, str]] = []

    def flush():
        if group:
            first, last = group[0][0], group[-1][0]
            label = f"Rows {first}-{last}" if first != last else f"Row {first}"
            segments.append(TextSegment(
                header + "\n" + "\n".join(line for _, line in group),
                None, label, prechunked=True,
            ))

    length = len(header)
    for number, line in data_rows:
        if len(header) + 1 + len(line) > budget:
            flush()
            group, length = [], len(header)
            for piece in row_splitter.split_text(line):
                segments.append(TextSegment(header + "\n" + piece, None, f"Row {number}", prechunked=True))
            continue
        if group and length + 1 + len(line) > budget:
            flush()
            group, length = [], len(header)
        group.append((number, line))
        length += 1 + len(line)
    flush()
    return segments, full_text


def _extract_segments(
    data: bytes, extension: str, settings: RagSettings
) -> tuple[list[TextSegment], list[str]]:
    extension = extension.lower()
    if extension not in SUPPORTED_DOCUMENT_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS:
        raise UploadProcessingError("This file type is not supported.")
    try:
        if extension == ".pdf":
            return _pdf_segments(data, settings)
        if extension == ".docx":
            return _docx_segments(data)
        if extension == ".txt":
            return _txt_segments(data)
        if extension == ".csv":
            return _csv_segments(data, settings)
        text = _clean_text(_extract_image(data, extension))
        return [TextSegment(text, None, None, "ocr")], [text]
    except UploadProcessingError:
        raise
    except Exception as exc:
        raise UploadProcessingError(f"{extension[1:].upper()} file could not be processed.") from exc


def _extract_upload_pages(data: bytes, extension: str) -> list[tuple[int | None, str]]:
    """Backward-compatible (page_number, text) view of an upload."""
    segments, _ = _extract_segments(data, extension, get_settings())
    return [(segment.page_number, segment.text) for segment in segments]


def make_splitter(settings: RagSettings | None = None) -> RecursiveCharacterTextSplitter:
    settings = settings or get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=SPLIT_SEPARATORS,
    )


def chunk_segments(
    segments: list[TextSegment],
    *,
    source_name: str,
    source_type: str,
    settings: RagSettings | None = None,
    doc_type: str | None = None,
    extra_metadata: dict | None = None,
) -> list[Document]:
    """Split segments into chunk Documents with source/page/section/chunk_index."""
    settings = settings or get_settings()
    splitter = make_splitter(settings)
    chunks: list[Document] = []
    for segment in segments:
        cleaned = _clean_text(segment.text)
        if not cleaned:
            continue
        pieces = [cleaned] if segment.prechunked else splitter.split_text(cleaned)
        for piece in pieces:
            if not piece.strip():
                continue
            metadata = dict(extra_metadata or {})
            metadata.update({
                "source_name": source_name,
                "source_type": source_type,
                "chunk_index": len(chunks),
            })
            if segment.page_number is not None:
                metadata["page_number"] = segment.page_number
            if segment.section:
                metadata["section"] = segment.section
            if segment.extraction != "text":
                metadata["extraction"] = segment.extraction
            if doc_type in retrieval.DOC_TYPES:
                metadata["doc_type"] = doc_type
            chunks.append(Document(page_content=piece, metadata=metadata))
    return chunks


def extract_upload_documents_and_text(
    data: bytes,
    extension: str,
    filename: str,
    *,
    doc_type: str | None = None,
) -> tuple[list[Document], str]:
    """Extract and chunk an upload.

    ``doc_type`` is optional ("hospital", "patient_upload" or "patient_report");
    when omitted it is derived at retrieval time from the ``username`` metadata.
    """
    settings = get_settings()
    segments, full_text = _extract_segments(data, extension, settings)
    chunks = chunk_segments(
        segments,
        source_name=filename,
        source_type=extension[1:].lower(),
        settings=settings,
        doc_type=doc_type,
    )
    if not chunks:
        raise UploadProcessingError("No readable text was found in this file.")
    return chunks, "\n\n".join(part for part in full_text if part.strip())


def extract_upload_text(data: bytes, extension: str) -> str:
    _, text = extract_upload_documents_and_text(data, extension, "Uploaded document")
    return text


def extract_upload_documents(
    data: bytes, extension: str, filename: str, *, doc_type: str | None = None
) -> list[Document]:
    chunks, _ = extract_upload_documents_and_text(data, extension, filename, doc_type=doc_type)
    return chunks


class UserScopedRetriever(BaseRetriever):
    """Patient-isolated hybrid retriever.

    Constructor arguments are backward compatible. New optional arguments:
    ``k`` (default RAG_TOP_K), ``max_distance`` (default RAG_MAX_DISTANCE) and
    ``scope`` ("all", "hospital" or "user"; ``only_hospital_documents=True`` is
    the same as ``scope="hospital"``).

    Scope rules (unchanged): hospital chunks are those without a ``username``;
    user chunks must have ``username == self.username`` and an ``upload_id`` in
    ``active_upload_ids``. With scope "all", up to ``k`` hospital and up to ``k``
    user chunks are returned, merged by RRF score.
    """

    vectorstore: Any
    username: str
    active_upload_ids: list[str]
    index_lock: Any
    k: int | None = None
    max_distance: float | None = None
    only_hospital_documents: bool = False
    scope: str | None = None

    @staticmethod
    def _add_citation(document: Document) -> Document:
        document.metadata.update(retrieval.normalize_metadata(document.metadata))
        return document

    def _effective_scope(self) -> str:
        if self.only_hospital_documents:
            return "hospital"
        scope = self.scope or "all"
        if scope not in retrieval.SCOPES:
            raise ValueError(f"Unknown retrieval scope: {scope!r}")
        return scope

    def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
        settings = get_settings()
        k = self.k or settings.top_k
        max_distance = settings.max_distance if self.max_distance is None else self.max_distance
        scope = self._effective_scope()
        results = []
        with self.index_lock:
            if scope in ("all", "hospital"):
                results.append(retrieval.scoped_hybrid_search(
                    self.vectorstore,
                    query,
                    retrieval.hospital_predicate,
                    ("hospital",),
                    k=k,
                    max_distance=max_distance,
                    settings=settings,
                ))
            if scope in ("all", "user") and self.active_upload_ids and self.username:
                active = frozenset(self.active_upload_ids)
                results.append(retrieval.scoped_hybrid_search(
                    self.vectorstore,
                    query,
                    retrieval.user_predicate(self.username, active),
                    ("user", self.username, active),
                    k=k,
                    max_distance=max_distance,
                    settings=settings,
                ))
        return retrieval.merge_scoped_results(*results)
