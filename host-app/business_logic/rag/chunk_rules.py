"""How a document's size decides its chunking, and how far a user may argue.

This is POLICY, and it lives here — in the host-app — on purpose. The RAG MCP
server is hands, not brain: it splits text with whatever size and overlap it is
handed and has no opinion about what those should be. Keeping the rules on this
side means the API, the validation and the UI defaults all read the same table,
and there is exactly one file to edit when the numbers change.

The shape of the rule: measure the document's character count, find its bucket,
and that bucket supplies a recommended chunk_size/overlap plus the range the
user may move within. Small documents get small chunks (a 1,500-char chunk of a
900-char note is just the whole note, and retrieval stops discriminating);
large documents get large ones (tiny chunks over 50k characters produce
thousands of vectors and answers stitched from fragments).

The min/max exist because "let the user decide" and "let the user break it" are
different things. Inside the range the trade-off is theirs; outside it, the
retrieval quality is bad enough that offering it would be a bug.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkBucket:
    """One row of the table: which documents it covers, and what they may use."""

    max_chars: int          # upper bound of this bucket, inclusive
    chunk_size: int         # recommended, pre-filled in the UI
    chunk_size_min: int
    chunk_size_max: int
    overlap: int            # recommended
    overlap_min: int
    overlap_max: int


# Ordered smallest-first; the first bucket whose max_chars fits wins. The last
# bucket's max_chars is the paid ceiling, so every allowed document has a home.
BUCKETS: tuple[ChunkBucket, ...] = (
    ChunkBucket(1_000,    300,   200,   400,    30,  20,  60),
    ChunkBucket(2_000,    500,   300,   600,    50,  30,  80),
    ChunkBucket(5_000,    700,   500,   900,    80,  50, 120),
    ChunkBucket(10_000,   900,   700, 1_100,   100,  70, 150),
    ChunkBucket(20_000, 1_100,   900, 1_300,   130, 100, 180),
    ChunkBucket(50_000, 1_300, 1_000, 1_600,   160, 120, 220),
    # Paid tiers. Reachable only once the plan check upstream allows the
    # character count to get this far — see source_limits.py.
    ChunkBucket(100_000, 1_500, 1_200, 1_800,  200, 150, 250),
    ChunkBucket(200_000, 1_800, 1_500, 2_200,  250, 180, 300),
)


def bucket_for(char_count: int) -> ChunkBucket:
    """The bucket a document of this size falls into.

    Anything larger than the last bucket still gets that bucket rather than an
    error: rejecting oversized input is the plan limit's job (source_limits.py),
    and it has already run by the time chunking is being planned. Returning the
    widest sensible settings here keeps this function total.
    """
    for bucket in BUCKETS:
        if char_count <= bucket.max_chars:
            return bucket
    return BUCKETS[-1]


def clamp_chunk_size(char_count: int, requested: int | None) -> int:
    """The chunk size to actually use: the user's, held inside its bucket."""
    bucket = bucket_for(char_count)
    if requested is None:
        return bucket.chunk_size
    return max(bucket.chunk_size_min, min(bucket.chunk_size_max, requested))


def clamp_overlap(char_count: int, chunk_size: int, requested: int | None) -> int:
    """The overlap to actually use.

    Bucket bounds first, then one more ceiling the table cannot express: overlap
    must stay below chunk_size. Equal values make every chunk start where the
    last one did, so the splitter never advances — a hang, not a bad setting.
    A user who moved chunk_size to its minimum and overlap to its maximum can
    reach that corner through choices each of which is legal alone.
    """
    bucket = bucket_for(char_count)
    value = bucket.overlap if requested is None else requested
    value = max(bucket.overlap_min, min(bucket.overlap_max, value))
    return min(value, max(1, chunk_size // 2))
