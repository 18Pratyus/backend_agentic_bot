"""Work out what a knowledge base build WOULD look like, before committing to it.

This is what makes the setup interactive rather than a form submission. The user
pastes text or picks a file; this measures it, checks it against their plan, and
answers with the settings it recommends plus the range they may move within. The
UI shows those as pre-filled defaults marked "Recommended", and only after the
user accepts or adjusts them does anything get created.

Nothing here writes to the database or the vector store. Planning is free and
repeatable — the user can change their mind about the file, or nudge a slider,
and ask again.
"""

from dataclasses import dataclass

from business_logic.rag.chunk_rules import bucket_for, clamp_chunk_size, clamp_overlap
from business_logic.rag.exceptions import RagSourceTooLargeError, RagSourceTooSmallError
from business_logic.rag.source_limits import (
    MAX_PASTED_CHARS,
    MIN_PASTED_CHARS,
    SOURCE_PASTED_TEXT,
    limits_for,
    word_count,
)


@dataclass(frozen=True)
class RagPlan:
    """The proposal shown to the user before a build starts."""

    char_count: int
    word_count: int
    chunk_size: int
    chunk_size_min: int
    chunk_size_max: int
    chunk_overlap: int
    chunk_overlap_min: int
    chunk_overlap_max: int
    estimated_chunks: int
    plan_name: str
    max_chars: int


def plan_for_text(text: str, **kwargs) -> RagPlan:
    """Plan for text already in hand — the pasted-text path.

    A file's text lives in the RAG server (it was extracted there), and only
    its measurements come back. So the real planner below takes counts, and
    this is the convenience wrapper for the case where the caller holds the
    string itself.
    """
    return plan_rag_setup(char_count=len(text), word_count=word_count(text), **kwargs)


def plan_rag_setup(
    *,
    char_count: int,
    word_count: int,
    source_type: str,
    plan: str | None = None,
    requested_chunk_size: int | None = None,
    requested_chunk_overlap: int | None = None,
) -> RagPlan:
    """Propose chunking settings for a source of this size.

    Takes measurements rather than the document, so that a 200,000-character
    PDF does not have to be carried into this process just to be counted — its
    text stays on the RAG server that extracted it.

    Raises RagSourceTooLargeError when it cannot be ingested at all, so the
    caller never has to inspect the returned plan to find out whether it is
    usable.
    """
    limits = limits_for(plan)

    # Pasted text is capped far below the plan limit on purpose: a chat box is
    # for a note, and anything longer is a document that belongs in a file where
    # it can be stored, re-read and cited by name.
    # Checked for every source, not just pasted text: a one-line .txt has the
    # same problem as a one-line paste. Named for the paste cap because that is
    # where a user is most likely to run into it.
    if char_count < MIN_PASTED_CHARS:
        raise RagSourceTooSmallError(
            f"That's only {char_count:,} characters. A knowledge base needs at "
            f"least {MIN_PASTED_CHARS:,} (about 100 words) to have enough "
            "material to search — otherwise every question returns the same "
            "passage. Add a bit more and try again."
        )

    if source_type == SOURCE_PASTED_TEXT and char_count > MAX_PASTED_CHARS:
        raise RagSourceTooLargeError(
            f"That's {char_count:,} characters — pasted text is limited to "
            f"{MAX_PASTED_CHARS:,} (about 800 words). Upload it as a PDF or "
            f".txt file instead and you can use up to {limits.max_chars:,}."
        )

    if char_count > limits.max_chars:
        raise RagSourceTooLargeError(
            f"That's {char_count:,} characters, over the {limits.max_chars:,} "
            f"limit on the {limits.name} plan (about {limits.max_words:,} words). "
            "Split it into smaller documents, or upgrade for a higher limit."
        )

    bucket = bucket_for(char_count)
    chunk_size = clamp_chunk_size(char_count, requested_chunk_size)
    chunk_overlap = clamp_overlap(char_count, chunk_size, requested_chunk_overlap)

    return RagPlan(
        char_count=char_count,
        word_count=word_count,
        chunk_size=chunk_size,
        chunk_size_min=bucket.chunk_size_min,
        chunk_size_max=bucket.chunk_size_max,
        chunk_overlap=chunk_overlap,
        chunk_overlap_min=bucket.overlap_min,
        chunk_overlap_max=bucket.overlap_max,
        estimated_chunks=estimate_chunks(char_count, chunk_size, chunk_overlap),
        plan_name=limits.name,
        max_chars=limits.max_chars,
    )


def estimate_chunks(char_count: int, chunk_size: int, chunk_overlap: int) -> int:
    """Roughly how many chunks these settings produce.

    Each chunk after the first advances by (size - overlap), so that stride —
    not the chunk size — is what decides the count. Shown to the user because
    it is the number that makes overlap concrete: raising it visibly costs more
    chunks, and therefore more embedding calls and more stored vectors.

    Approximate by design; the real splitter shifts cuts to sentence boundaries.
    """
    if char_count <= 0:
        return 0
    stride = max(1, chunk_size - chunk_overlap)
    if char_count <= chunk_size:
        return 1
    return 1 + -(-(char_count - chunk_size) // stride)  # ceiling division
