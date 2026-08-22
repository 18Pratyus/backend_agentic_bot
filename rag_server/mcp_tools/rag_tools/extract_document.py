"""Tool: read a staged file and hold its text for the rest of the job."""

import job_state
from extraction.extract_document import extract_document as _read_file


def extract_document(rag_job_id: str, file_path: str, source_name: str = "") -> str:
    """Step 1 of building a knowledge base: read the document's text.

    Supports PDF (text-based, not scans) and plain text. The text is kept on the
    server under this job id — it is NOT returned to you, because a full
    document would flood your context and you do not need to read it to index it.

    Args:
        rag_job_id: Identifier for this ingestion job. Use the same one for
            every step, so each step can find what the previous one produced.
        file_path: Absolute path to the staged file.
        source_name: Original filename, shown to the user in citations later.

    Returns:
        How much text was found, and a short preview so you can confirm it
        looks like the right document. Call chunk_document next.
    """
    state = job_state.get_or_create(rag_job_id)
    document = _read_file(file_path)

    state.source_path = file_path
    state.source_name = source_name or file_path.rsplit("/", 1)[-1]
    state.text = document.text
    state.step = "extracted"

    preview = document.text[:300].replace("\n", " ").strip()
    return (
        f"Extracted {len(document.text):,} characters "
        f"({len(document.text.split()):,} words) from {state.source_name} "
        f"across {document.page_count} page(s).\n"
        f"Preview: {preview}...\n"
        "Next: call chunk_document with the chunk_size and chunk_overlap you were given."
    )
