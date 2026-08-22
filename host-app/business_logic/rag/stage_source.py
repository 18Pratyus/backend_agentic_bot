"""Put the user's source on disk, where the RAG server can read it.

Everything becomes a FILE, including pasted text. That is the point of this
module: downstream — the job row, the MCP tool, the extractor — there is exactly
one input shape, a path. A second code path for "text that came from a textarea"
would have to be kept in step with the file path forever, for no gain.

Files are laid out per user (uploads/rag/<user_id>/<job_id>.<ext>) so one user's
sources are never in a directory another user's job walks, and deleting a user
means deleting one directory.
"""

import re
from pathlib import Path

from business_logic.rag.exceptions import RagSourceTypeError
from business_logic.rag.source_limits import (
    MAX_UPLOAD_BYTES,
    is_allowed_filename,
)
from core.config import RAG_UPLOADS_DIR

# user_id and job_id are UUIDs we generate, but they are interpolated into a
# filesystem path — so they are checked rather than trusted, and a future change
# that lets either be user-supplied cannot turn into a path traversal.
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _job_dir(user_id: str, rag_job_id: str) -> Path:
    if not _SAFE_ID.match(user_id) or not _SAFE_ID.match(rag_job_id):
        raise RagSourceTypeError("Malformed identifier.")
    directory = RAG_UPLOADS_DIR / user_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def stage_uploaded_file(
    *, user_id: str, rag_job_id: str, filename: str, content: bytes
) -> Path:
    """Write an uploaded PDF or .txt to disk and return its path."""
    if not is_allowed_filename(filename):
        raise RagSourceTypeError(
            f"{filename!r} isn't supported. Upload a PDF or a .txt file."
        )
    if len(content) > MAX_UPLOAD_BYTES:
        raise RagSourceTypeError(
            f"That file is {len(content) / 1_048_576:.1f}MB, over the "
            f"{MAX_UPLOAD_BYTES // 1_048_576}MB upload limit."
        )
    if not content:
        raise RagSourceTypeError("That file is empty.")

    # The stored name comes from ids we control plus the extension — never from
    # the uploaded filename, which is attacker-chosen. The original is kept in
    # the job row (source_filename) for display only.
    suffix = ".pdf" if filename.lower().endswith(".pdf") else ".txt"
    path = _job_dir(user_id, rag_job_id) / f"{rag_job_id}{suffix}"
    path.write_bytes(content)
    return path


def stage_pasted_text(*, user_id: str, rag_job_id: str, text: str) -> Path:
    """Write pasted text to a .txt file and return its path."""
    if not text.strip():
        raise RagSourceTypeError("There's no text to add.")

    path = _job_dir(user_id, rag_job_id) / f"{rag_job_id}.txt"
    path.write_text(text, encoding="utf-8")
    return path


def discard_source(path: str | Path | None) -> None:
    """Delete a staged file. Missing is fine — the goal state is 'gone'."""
    if not path:
        return
    Path(path).unlink(missing_ok=True)
