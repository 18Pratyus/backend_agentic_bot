"""
WHAT things say — easyOCR text reader.

Reads the text inside one cropped element region, so a detected box becomes a
labelled control ("Sign in", "Username") instead of an anonymous rectangle. That
label is what the agent matches the user's intent against.

Reader is loaded once per process (it initialises a torch model, which is slow).
"""

import easyocr

import settings
from logger import get_logger

log = get_logger("text_reader")

_reader = None


def _load():
    global _reader
    if _reader is None:
        log.info("loading easyOCR %s ...", settings.OCR_LANGS)
        _reader = easyocr.Reader(settings.OCR_LANGS)
        log.info("ocr ready")
    return _reader


def read_text(crop) -> str:
    """Read text from a numpy image crop. Returns '' when there is nothing legible.

    Never raises: an unreadable crop (blank, tiny, odd colours) is a normal outcome
    on a real page, not an error worth aborting a whole perception pass for.
    """
    if crop is None or getattr(crop, "size", 0) == 0:
        return ""
    try:
        parts = _load().readtext(crop, detail=0)
        return " ".join(parts).strip()
    except Exception as ex:
        log.warning("ocr failed on a crop: %s", ex)
        return ""
