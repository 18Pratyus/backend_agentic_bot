"""Reading jobs back — for the progress card, and for the "your documents" list.

Every read is scoped by user_id rather than filtered afterwards. A job id is a
UUID and unguessable, but "unguessable" is not an access control, and one
missing WHERE clause in a route would otherwise expose another user's document
history.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from business_logic.rag.exceptions import RagJobNotFoundError
from database.models import RagJob

# Statuses that mean "still working". The UI polls while a job is in one of
# these and stops when it isn't, so the set lives here rather than being spelled
# out again in the frontend.
ACTIVE_STATUSES = ("pending", "extracting", "chunking", "embedding")


def get_rag_job(db: Session, rag_job_id: str, user_id: str) -> RagJob:
    """One job, or a not-found error if it isn't this user's."""
    job = db.scalar(
        select(RagJob).where(
            RagJob.rag_job_id == rag_job_id, RagJob.user_id == user_id
        )
    )
    if job is None:
        raise RagJobNotFoundError(f"No RAG job {rag_job_id}")
    return job


def list_rag_jobs(db: Session, user_id: str, limit: int = 50) -> list[RagJob]:
    """This user's jobs, newest first — what they have fed their assistant."""
    return list(
        db.scalars(
            select(RagJob)
            .where(RagJob.user_id == user_id)
            .order_by(RagJob.created_at.desc())
            .limit(limit)
        )
    )


def is_active(job: RagJob) -> bool:
    return job.status in ACTIVE_STATUSES
