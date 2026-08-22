"""Split text into overlapping chunks, preferring to cut where a human would.

Two ideas, and only two:

  overlap    Consecutive chunks share their last/first `overlap` characters, so
             a sentence that straddles a boundary survives whole in one of them.
             Without it, the one passage that answers a question can be sliced
             in half and never retrieved.

  soft edges A cut is nudged backwards to the nearest paragraph break, then
             sentence end, then space, as long as that costs less than a
             quarter of the chunk. Cutting mid-word produces chunks that embed
             slightly wrong and read badly when shown as a citation.

Character-based, not token-based, on purpose: the size the user chose is in
characters (that is what chunk_rules.py speaks), and a document is a string
long before it is tokens. The embedding model's own limit is far above the
largest bucket, so tokens never become the binding constraint.
"""

from dataclasses import dataclass

# How far back a cut may be pulled to land on a nicer boundary, as a fraction
# of chunk_size. Beyond this the chunks start varying enough in size that the
# user's setting stops meaning much.
_MAX_BACKTRACK_RATIO = 0.25

# Tried in order: paragraph break, then end of sentence, then any whitespace.
_BOUNDARIES = ("\n\n", ". ", ".\n", "! ", "? ", "\n", " ")


@dataclass(frozen=True)
class Chunk:
    index: int      # position in the document, 0-based; kept as vector metadata
    text: str
    start: int      # character offset into the source, useful for citations
    end: int


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Cut `text` into chunks of about `chunk_size`, overlapping by `chunk_overlap`.

    The caller is expected to have clamped both values (chunk_rules.py). The one
    invariant re-checked here is overlap < chunk_size: equal values make every
    chunk start where the previous one did, and the loop would never terminate.
    """
    text = text.strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size}) — otherwise chunking cannot advance."
        )

    chunks: list[Chunk] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        # Only the final chunk is allowed to be short, so a boundary search on
        # it would trim real content off the end of the document for nothing.
        if end < length:
            end = _soft_boundary(text, start, end, chunk_size)

        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(index=len(chunks), text=piece, start=start, end=end))

        if end >= length:
            break
        # Step forward by size-minus-overlap. max(1, ...) is belt-and-braces
        # against a pathological argument pair slipping past the check above.
        start = max(start + 1, end - chunk_overlap)

    return chunks


def _soft_boundary(text: str, start: int, hard_end: int, chunk_size: int) -> int:
    """Pull `hard_end` back to the nearest natural break, if one is close enough."""
    earliest = max(start + 1, hard_end - int(chunk_size * _MAX_BACKTRACK_RATIO))

    for marker in _BOUNDARIES:
        found = text.rfind(marker, earliest, hard_end)
        if found != -1:
            # Cut AFTER the marker so the sentence keeps its full stop and the
            # next chunk doesn't open with stray punctuation.
            return found + len(marker)

    return hard_end
