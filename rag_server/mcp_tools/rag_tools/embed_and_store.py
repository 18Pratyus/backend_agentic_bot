"""Tool: embed the chunks and write them into the user's namespace."""

import job_state
from embedding.gemini_embedder import embed_documents
from logger import get_logger
from vectorstore.upsert_vectors import upsert_chunks

log = get_logger("embed_and_store")


def embed_and_store(rag_job_id: str, namespace: str) -> str:
    """Step 3, the last one: turn the chunks into vectors and store them.

    The namespace is what keeps this user's data separate from everyone else's.
    Use exactly the namespace you were given — never one you construct or guess.
    Writing into the wrong namespace would put one user's private documents
    where another user's questions can find them.

    This step is the slow one: it calls the embedding model for every chunk and
    then writes to the vector database. Expect it to take a while on a long
    document.

    Args:
        rag_job_id: The same job id used for the earlier steps.
        namespace: The user's namespace, given to you at the start of the job.

    Returns:
        How many vectors were stored. After this the knowledge base is ready
        to answer questions.
    """
    state = job_state.get(rag_job_id)
    if state is None or not state.chunks:
        return (f"No chunks for job {rag_job_id!r}. "
                "Call extract_document and chunk_document first.")
    if not namespace:
        return "A namespace is required — refusing to store vectors without one."

    vectors = embed_documents([chunk["text"] for chunk in state.chunks])
    result = upsert_chunks(
        namespace=namespace,
        rag_job_id=rag_job_id,
        chunks=state.chunks,
        vectors=vectors,
    )

    state.namespace = namespace
    state.stored_vectors = result.upserted
    state.step = "stored"

    return (
        f"Stored {result.upserted} vectors in namespace {namespace!r} "
        f"({result.batches} batch(es)). The knowledge base is ready — "
        "questions can now be answered from this document."
    )
