"""Tool: split the extracted text into overlapping chunks."""

import job_state
from chunking.split_text import split_text


def chunk_document(rag_job_id: str, chunk_size: int, chunk_overlap: int) -> str:
    """Step 2: cut the document into overlapping pieces, ready to embed.

    chunk_size and chunk_overlap are decided for you before the job starts —
    pass through the values you were given rather than inventing your own. They
    were chosen from the document's length and the user's own adjustment, and
    guessing different ones produces a knowledge base that does not match what
    the user agreed to.

    Args:
        rag_job_id: The same job id used for extract_document.
        chunk_size: Target characters per chunk.
        chunk_overlap: Characters each chunk repeats from the previous one, so a
            sentence spanning a boundary survives intact in one of them.

    Returns:
        How many chunks were produced. Call embed_and_store next.
    """
    state = job_state.get(rag_job_id)
    if state is None or not state.text:
        return (f"No extracted text for job {rag_job_id!r}. "
                "Call extract_document first.")

    chunks = split_text(state.text, chunk_size, chunk_overlap)
    state.chunks = [
        {
            "index": chunk.index,
            "text": chunk.text,
            "start": chunk.start,
            "end": chunk.end,
            "source": state.source_name,
        }
        for chunk in chunks
    ]
    state.step = "chunked"

    average = sum(len(c.text) for c in chunks) // len(chunks) if chunks else 0
    return (
        f"Split into {len(chunks)} chunks "
        f"(target {chunk_size} chars, overlap {chunk_overlap}, average {average}).\n"
        "Next: call embed_and_store with this user's namespace."
    )
