"""Chunking policy, plan limits and the planner that combines them.

These are the numbers the product agreed on, so they are asserted as VALUES,
not just as "some bucket was returned". A silent change to the table would
otherwise pass every structural test while giving users different chunking than
they were promised.
"""

import pytest

from business_logic.rag.chunk_rules import (
    BUCKETS,
    bucket_for,
    clamp_chunk_size,
    clamp_overlap,
)
from business_logic.rag.exceptions import RagSourceTooLargeError
from business_logic.rag.plan_rag_setup import estimate_chunks, plan_for_text, plan_rag_setup
from business_logic.rag.source_limits import MAX_PASTED_CHARS, limits_for


# --- the agreed table -------------------------------------------------------

@pytest.mark.parametrize(
    "char_count,chunk_size,overlap",
    [
        (500, 300, 30),
        (1_500, 500, 50),
        (4_000, 700, 80),
        (9_000, 900, 100),
        (15_000, 1_100, 130),
        (40_000, 1_300, 160),
        (80_000, 1_500, 200),
        (150_000, 1_800, 250),
    ],
)
def test_bucket_defaults_match_the_agreed_table(char_count, chunk_size, overlap):
    bucket = bucket_for(char_count)
    assert (bucket.chunk_size, bucket.overlap) == (chunk_size, overlap)


def test_buckets_are_ordered_and_cover_every_size():
    """Ordered ascending, and each bucket's recommendation sits inside its own
    range — a default outside its bounds would be un-selectable in the UI."""
    boundaries = [bucket.max_chars for bucket in BUCKETS]
    assert boundaries == sorted(boundaries)

    for bucket in BUCKETS:
        assert bucket.chunk_size_min <= bucket.chunk_size <= bucket.chunk_size_max
        assert bucket.overlap_min <= bucket.overlap <= bucket.overlap_max


def test_oversized_documents_still_get_a_bucket():
    """bucket_for stays total: rejecting oversized input is the plan limit's
    job, and it has already run by the time chunking is planned."""
    assert bucket_for(10_000_000) is BUCKETS[-1]


# --- clamping ---------------------------------------------------------------

def test_requested_values_are_held_inside_their_bucket():
    assert clamp_chunk_size(4_000, 99_999) == 900     # bucket max
    assert clamp_chunk_size(4_000, 1) == 500          # bucket min
    assert clamp_chunk_size(4_000, 800) == 800        # inside: respected


def test_overlap_can_never_reach_chunk_size():
    """Equal values make every chunk start where the last one did, so the
    splitter cannot advance. Reachable through choices that are each legal
    alone: smallest chunk_size in the bucket, largest overlap."""
    size = clamp_chunk_size(4_000, 1)                 # 500
    overlap = clamp_overlap(4_000, size, 99_999)      # would be 120
    assert overlap < size


def test_omitted_values_fall_back_to_the_recommendation():
    assert clamp_chunk_size(15_000, None) == 1_100
    assert clamp_overlap(15_000, 1_100, None) == 130


# --- plan limits ------------------------------------------------------------

def test_free_plan_is_50k_chars_and_unknown_plans_resolve_down():
    assert limits_for("free").max_chars == 50_000
    assert limits_for("paid").max_chars == 200_000
    # A typo or a stale value must never be a way to buy the paid ceiling.
    assert limits_for("enterprise").max_chars == 50_000
    assert limits_for(None).max_chars == 50_000


def test_paste_is_capped_far_below_the_plan_limit():
    with pytest.raises(RagSourceTooLargeError, match="pasted text is limited"):
        plan_for_text("x" * (MAX_PASTED_CHARS + 1), source_type="pasted_text")

    # The same text as a FILE is fine — the cap is about the input method.
    assert plan_for_text("x" * (MAX_PASTED_CHARS + 1), source_type="file_upload")


def test_over_plan_documents_are_refused_with_an_actionable_message():
    with pytest.raises(RagSourceTooLargeError) as excinfo:
        plan_rag_setup(char_count=60_000, word_count=9_000, source_type="file_upload")

    message = str(excinfo.value)
    assert "50,000" in message and "upgrade" in message

    # Same document, paid plan: allowed.
    assert plan_rag_setup(
        char_count=60_000, word_count=9_000, source_type="file_upload", plan="paid"
    ).chunk_size == 1_500


# --- estimation -------------------------------------------------------------

def test_chunk_estimate_accounts_for_overlap():
    """Overlap shortens the stride, so more overlap means MORE chunks. This is
    the number shown to the user, and it is what makes the setting concrete."""
    few = estimate_chunks(10_000, 1_000, 100)
    many = estimate_chunks(10_000, 1_000, 500)
    assert many > few


def test_a_document_shorter_than_one_chunk_is_one_chunk():
    assert estimate_chunks(300, 1_000, 100) == 1
    assert estimate_chunks(0, 1_000, 100) == 0
