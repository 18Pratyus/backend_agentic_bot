"""Create the rag_jobs row for a build the user has just approved.

Deliberately does NOT start the work. Creating the record and running the
pipeline are separated so the HTTP request that submits a document returns
immediately with a job id, and the (slow, embedding-bound) build happens
elsewhere — see run_rag_job.py and job_runner.py.

The settings stored on the row are the ones that will actually be used: the
user's choices, already clamped to their bucket. Storing what was agreed rather
than re-deriving it later means a job's history stays truthful even if the
rules in chunk_rules.py change afterwards.
"""

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.orm import Session

from business_logic.rag.chunk_rules import clamp_chunk_size, clamp_overlap
from business_logic.rag.exceptions import RagStorageModeUnavailableError
from business_logic.rag.namespace import validate_namespace
from business_logic.rag.plan_rag_setup import estimate_chunks
from business_logic.rag.source_limits import (
    STORAGE_MODES,
    STORAGE_OWN_INFRA,
    STORAGE_PLATFORM,
)
from core.config import get_settings
from database.models import RagJob
from database.timestamps import now_sqlite_format


@dataclass(frozen=True)
class NewRagJob:
    job: RagJob
    estimated_chunks: int


def create_rag_job(
    db: Session,
    *,
    rag_job_id: str,
    user_id: str,
    conversation_id: str | None,
    namespace: str,
    source_type: str,
    source_path: Path,
    source_filename: str,
    char_count: int,
    word_count: int,
    chunk_size: int | None,
    chunk_overlap: int | None,
    storage_mode: str = STORAGE_PLATFORM,
) -> NewRagJob:
    """Record an approved build as a pending job.

    rag_job_id is passed IN rather than generated here: it already named the
    staged file, and the source was already extracted under it on the RAG
    server. Minting a second id at this point would orphan both.
    """
    if storage_mode not in STORAGE_MODES:
        raise RagStorageModeUnavailableError(f"Unknown storage mode {storage_mode!r}.")
    if storage_mode == STORAGE_OWN_INFRA:
        # The column, the API and the UI already speak in these terms so that
        # switching it on later is a feature flag rather than a migration. Until
        # then it is refused here — one place, not scattered through the flow.
        raise RagStorageModeUnavailableError(
            "Using your own vector database is coming soon. For now your data is "
            "stored on our infrastructure, isolated in a namespace only you can query."
        )

    settings = get_settings()

    # Clamped again here, not just at planning time. Planning is advisory and
    # its result never left the client; this is the value that gets stored and
    # acted on, so it is the one that has to be inside the allowed range.
    size = clamp_chunk_size(char_count, chunk_size)
    overlap = clamp_overlap(char_count, size, chunk_overlap)

    job = RagJob(
        rag_job_id=rag_job_id,
        user_id=user_id,
        conversation_id=conversation_id,
        storage_mode=storage_mode,
        source_type=source_type,
        source_ref=str(source_path),
        source_filename=source_filename,
        char_count=char_count,
        word_count=word_count,
        chunk_size=size,
        chunk_overlap=overlap,
        status="pending",
        pinecone_namespace=validate_namespace(db, namespace, user_id=user_id),
        embedding_model=settings.rag_embedding_model,
        embedding_dimension=settings.rag_embedding_dimension,
        progress_percent=0,
        created_at=now_sqlite_format(),
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    return NewRagJob(job=job, estimated_chunks=estimate_chunks(char_count, size, overlap))
