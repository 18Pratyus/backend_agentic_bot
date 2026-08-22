"""The per-user RAG agent: written once a build succeeds, read on every question.

This is the row that makes the "spawned sub-agent" durable. The orchestrator
decides ONCE — when the user first asks for a knowledge base — and the result of
that decision is recorded here. Every later question skips the orchestrator
entirely: look up this user's agent, use its namespace and its embedding model,
answer. That is what stops a routing decision from being re-litigated on every
message, and what lets many users' questions run at the same time without any
shared state between them.

Idempotent on purpose. A second upload does not create a second agent; it adds
vectors to the same namespace and bumps the counter. One user has one knowledge
base, which is the model the UI presents.
"""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import RagAgent, RagJob
from database.timestamps import now_sqlite_format


def agent_name_for(username: str) -> str:
    """A readable name for the agent, shown to the user and written to logs."""
    return f"rag-agent-{username}"


def get_agent(db: Session, user_id: str) -> RagAgent | None:
    """This user's knowledge-base agent, or None if they have not built one."""
    return db.scalar(
        select(RagAgent).where(
            RagAgent.user_id == user_id, RagAgent.status == "active"
        )
    )


def register_agent(db: Session, *, job: RagJob, username: str, vectors_added: int) -> RagAgent:
    """Record (or update) the agent that owns the namespace this job built.

    Called only after vectors are safely stored — an agent row is a promise that
    there is something to search, so writing it earlier would let a question be
    routed at a namespace that is still empty.
    """
    agent = get_agent(db, job.user_id)

    if agent is None:
        agent = RagAgent(
            rag_agent_id=str(uuid.uuid4()),
            user_id=job.user_id,
            agent_name=agent_name_for(username),
            storage_mode=job.storage_mode,
            pinecone_index=_index_name(),
            pinecone_namespace=job.pinecone_namespace,
            # Pinned from the job, not from current settings: a question must be
            # embedded by the same model that embedded the documents, so this
            # must not drift when the platform default changes.
            embedding_model=job.embedding_model,
            embedding_dimension=job.embedding_dimension,
            vector_count=vectors_added,
            status="active",
            created_at=now_sqlite_format(),
        )
        db.add(agent)
    else:
        agent.vector_count += vectors_added

    db.flush()
    job.rag_agent_id = agent.rag_agent_id
    db.commit()
    db.refresh(agent)
    return agent


def touch_agent(db: Session, agent: RagAgent) -> None:
    """Record that the agent answered something, for 'last used' in the UI."""
    agent.last_used_at = now_sqlite_format()
    db.commit()


def _index_name() -> str:
    from core.config import get_settings

    return get_settings().pinecone_index_name
