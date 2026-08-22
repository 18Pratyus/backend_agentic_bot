"""Turn a staged file into plain text.

Two formats, one function. PDF goes through PyMuPDF; anything else is read as
UTF-8 text. Both paths return text plus a page count, so a caller can report
"12 pages" for a PDF and "1" for a note without knowing which it got.

Pasted text reaches here as a .txt file the host-app wrote, so this is the only
door into the pipeline and there is no second code path to keep in sync.
"""

from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

from logger import get_logger

log = get_logger("extraction")


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    page_count: int


class UnreadableDocumentError(Exception):
    """The file exists but no text could be taken out of it."""


def extract_document(path: str) -> ExtractedDocument:
    source = Path(path)
    if not source.is_file():
        raise UnreadableDocumentError(f"No file at {path}")

    if source.suffix.lower() == ".pdf":
        return _extract_pdf(source)
    return _extract_text_file(source)


def _extract_pdf(source: Path) -> ExtractedDocument:
    """Page text, joined in reading order.

    A PDF that yields nothing is almost always a scan — pages of images with no
    text layer. That is worth saying plainly, because the alternative is a job
    that "succeeds" into an empty knowledge base and a user who cannot tell why
    every answer is "I don't know".
    """
    try:
        with fitz.open(source) as document:
            pages = [page.get_text("text") for page in document]
    except Exception as exc:
        raise UnreadableDocumentError(f"Could not read PDF: {exc}") from exc

    text = "\n\n".join(page.strip() for page in pages if page.strip())
    if not text.strip():
        raise UnreadableDocumentError(
            "This PDF has no selectable text — it looks like a scan or images. "
            "Try a text-based PDF, or paste the text directly."
        )

    log.info("extracted %d pages, %d chars from %s", len(pages), len(text), source.name)
    return ExtractedDocument(text=text, page_count=len(pages))


def _extract_text_file(source: Path) -> ExtractedDocument:
    # errors="replace" rather than strict: one bad byte in a mostly-fine file
    # should cost that character, not the whole upload.
    try:
        text = source.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        raise UnreadableDocumentError(f"Could not read file: {exc}") from exc

    if not text.strip():
        raise UnreadableDocumentError("The file is empty.")

    log.info("extracted %d chars from %s", len(text), source.name)
    return ExtractedDocument(text=text, page_count=1)
