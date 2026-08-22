"""Write chunk vectors into one user's namespace.

Vector ids are deterministic — "<rag_job_id>#<chunk_index>" — which makes an
upsert idempotent. A job that is retried after failing halfway overwrites the
chunks it already wrote instead of storing a second copy of them, so a retry
cannot inflate a knowledge base with duplicates that then crowd out real
results at query time.

The chunk's own text is stored as metadata alongside its vector. Pinecone
returns metadata with each match, so retrieval hands back the passage itself
and there is no second round-trip to a document store to turn ids into text.
"""

from dataclasses import dataclass

import settings
from logger import get_logger
from vectorstore.pinecone_index import VectorStoreError, get_index

log = get_logger("upsert")


@dataclass(frozen=True)
class UpsertResult:
    upserted: int
    batches: int


def upsert_chunks(
    *,
    namespace: str,
    rag_job_id: str,
    chunks: list[dict],
    vectors: list[list[float]],
) -> UpsertResult:
    """Store `vectors` under `namespace`, each carrying its chunk as metadata.

    chunks[i] describes vectors[i]; each is {"index", "text", "start", "end"}.
    """
    if len(chunks) != len(vectors):
        raise VectorStoreError(
            f"{len(chunks)} chunks but {len(vectors)} vectors — refusing to store "
            "misaligned data."
        )
    if not chunks:
        return UpsertResult(upserted=0, batches=0)

    index = get_index()

    records = [
        {
            "id": f"{rag_job_id}#{chunk['index']}",
            "values": vector,
            "metadata": {
                "rag_job_id": rag_job_id,
                "chunk_index": chunk["index"],
                "text": str(chunk["text"])[: settings.MAX_METADATA_TEXT_CHARS],
                "char_start": chunk.get("start", 0),
                "char_end": chunk.get("end", 0),
                # Carried so a citation can name its source without a DB lookup.
                "source": chunk.get("source", ""),
            },
        }
        for chunk, vector in zip(chunks, vectors)
    ]

    upserted = 0
    batches = 0
    for start in range(0, len(records), settings.UPSERT_BATCH_SIZE):
        batch = records[start:start + settings.UPSERT_BATCH_SIZE]
        try:
            index.upsert(vectors=batch, namespace=namespace)
        except Exception as exc:
            # Report how far it got: the caller records that as progress, and a
            # retry re-writes the same ids harmlessly.
            raise VectorStoreError(
                f"Upsert failed after {upserted} vectors: {exc}"
            ) from exc
        upserted += len(batch)
        batches += 1

    log.info("upserted %d vectors into namespace %r in %d batches",
             upserted, namespace, batches)
    return UpsertResult(upserted=upserted, batches=batches)


def delete_namespace(namespace: str) -> None:
    """Remove everything in one user's namespace.

    A missing namespace is not an error — deleting a knowledge base that was
    never built should leave the caller in the state it asked for, not raise.
    """
    try:
        get_index().delete(delete_all=True, namespace=namespace)
        log.info("deleted namespace %r", namespace)
    except Exception as exc:
        if "not found" in str(exc).lower() or "404" in str(exc):
            return
        raise VectorStoreError(f"Could not delete namespace {namespace!r}: {exc}") from exc
