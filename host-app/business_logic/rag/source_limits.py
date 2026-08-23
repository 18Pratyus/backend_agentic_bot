"""What a user is allowed to feed their knowledge base, and on which plan.

Three separate limits, deliberately not one:

  paste cap    Pasting into a chat box is for a note, not a corpus. Held far
               below the plan cap so a wall of text is redirected to a file
               upload rather than silently truncated.
  plan cap     Total characters one job may ingest. This is the cost lever —
               every character becomes an embedding call and a stored vector.
  file types   PDF and plain text only. Both extract to text with no format
               guessing; anything else would need a converter whose failures
               would surface as mysteriously empty knowledge bases.

Enforcing the plan cap on the EXTRACTED text, not the uploaded file size, is
the point that matters: a 300KB PDF can be mostly images and yield 2,000
characters, and a 300KB .txt is 300,000. Bytes on disk say nothing about how
much work ingestion is.
"""

from dataclasses import dataclass

# Storage modes. Only PLATFORM is selectable today; OWN_INFRA is declared now
# so the column, the API and the UI all already speak in these terms, and
# turning it on later is a feature flag rather than a schema change.
STORAGE_PLATFORM = "platform"
STORAGE_OWN_INFRA = "own_infra"
STORAGE_MODES = (STORAGE_PLATFORM, STORAGE_OWN_INFRA)

SOURCE_FILE_UPLOAD = "file_upload"
SOURCE_PASTED_TEXT = "pasted_text"

# Pasted text: ~800 words. Long enough for a page of notes, short enough that
# anything bigger is genuinely a document and belongs in a file.
MAX_PASTED_CHARS = 4_000

# Below this there is not enough material to retrieve against: a couple of
# sentences produces one chunk, and every question then returns that same chunk
# whether or not it is relevant — which reads as the feature being broken
# rather than as the input being too small. ~100 words.
MIN_PASTED_CHARS = 500

ALLOWED_EXTENSIONS = (".pdf", ".txt")
ALLOWED_MIME_TYPES = ("application/pdf", "text/plain")

# A generous ceiling on bytes accepted before extraction, so a huge upload is
# refused at the door instead of after being read into memory. The real limit
# is the character cap below, checked once the text is out.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@dataclass(frozen=True)
class PlanLimits:
    name: str
    max_chars: int
    max_words: int


# Free is 50,000 characters / ~8,000 words. Paid lifts it to the top of the
# chunk-rules table (200,000) — beyond that, chunking has no bucket and the
# cost per job stops being a background task.
PLANS: dict[str, PlanLimits] = {
    "free": PlanLimits(name="free", max_chars=50_000, max_words=8_000),
    "paid": PlanLimits(name="paid", max_chars=200_000, max_words=32_000),
}

DEFAULT_PLAN = "free"


def limits_for(plan: str | None) -> PlanLimits:
    """The caps for a plan, falling back to free for anything unrecognised.

    Unknown plans resolve DOWN, never up: a typo or a stale value must not be
    a way to buy the paid ceiling.
    """
    return PLANS.get((plan or DEFAULT_PLAN).lower(), PLANS[DEFAULT_PLAN])


def word_count(text: str) -> int:
    return len(text.split())


def is_allowed_filename(filename: str) -> bool:
    return filename.lower().endswith(ALLOWED_EXTENSIONS)
