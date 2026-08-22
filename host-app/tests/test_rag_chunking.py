"""The text splitter — the one piece of RAG whose bugs are invisible.

A bad split does not raise; it produces chunks that embed slightly wrong and
answers that are slightly worse, with nothing in the logs. So the properties
that matter are asserted directly: overlap really overlaps, nothing is lost,
and the loop always terminates.
"""

import pytest

from chunking.split_text import split_text

PROSE = (
    "The first sentence introduces the topic. The second develops it further. "
    "A third adds detail that matters.\n\n"
    "A new paragraph begins here. It continues for a while, long enough that "
    "the splitter has to make a decision about where to cut it.\n\n"
) * 6


def test_chunks_cover_the_whole_document():
    """Nothing may be dropped. A gap is a passage that can never be retrieved,
    and the user has no way to discover it is missing."""
    chunks = split_text(PROSE, 400, 60)

    assert chunks[0].start == 0
    for earlier, later in zip(chunks, chunks[1:]):
        # The next chunk starts before the previous one ended — that IS overlap.
        assert later.start < earlier.end, "gap between chunks"


def test_consecutive_chunks_share_text():
    chunks = split_text(PROSE, 400, 80)
    assert len(chunks) > 2

    for earlier, later in zip(chunks, chunks[1:]):
        overlap_region = PROSE[later.start:earlier.end].strip()
        assert overlap_region, "consecutive chunks share no text"


def test_cuts_prefer_natural_boundaries():
    """A cut mid-word makes a chunk that reads badly as a citation and embeds
    slightly wrong. Most chunks should end at punctuation or whitespace."""
    chunks = split_text(PROSE, 400, 60)
    clean = [c for c in chunks[:-1] if c.text.rstrip().endswith((".", "!", "?"))]
    assert len(clean) >= len(chunks[:-1]) * 0.7


def test_indices_are_sequential_from_zero():
    """chunk_index is stored as vector metadata and used to order citations."""
    chunks = split_text(PROSE, 300, 40)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_a_short_document_is_a_single_chunk():
    chunks = split_text("Just one short sentence.", 1_000, 100)
    assert len(chunks) == 1
    assert chunks[0].text == "Just one short sentence."


def test_empty_input_produces_nothing():
    assert split_text("", 500, 50) == []
    assert split_text("   \n\n  ", 500, 50) == []


def test_overlap_at_or_above_chunk_size_is_refused():
    """The guard that prevents an infinite loop: chunks would never advance."""
    with pytest.raises(ValueError, match="cannot advance"):
        split_text(PROSE, 500, 500)
    with pytest.raises(ValueError, match="cannot advance"):
        split_text(PROSE, 500, 900)


def test_zero_or_negative_chunk_size_is_refused():
    with pytest.raises(ValueError, match="must be positive"):
        split_text(PROSE, 0, 0)


def test_terminates_on_pathological_settings():
    """Minimum stride of 1 character. Slow, but it must finish."""
    chunks = split_text("a" * 500, 10, 9)
    assert len(chunks) > 1
    assert chunks[-1].end == 500
