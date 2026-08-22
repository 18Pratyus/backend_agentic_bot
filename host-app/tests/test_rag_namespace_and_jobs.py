"""Namespaces, job records and the per-user agent registry.

The theme running through these: a namespace is the ONLY thing separating one
user's private documents from another's, so most of what is asserted here is
that it cannot be shared, guessed into, or silently reassigned.
"""

import uuid

import pytest
from sqlalchemy import text

from business_logic.conversation.create_conversation import create_conversation
from business_logic.rag.create_rag_job import create_rag_job
from business_logic.rag.exceptions import RagStorageModeUnavailableError
from business_logic.rag.get_rag_job import get_rag_job, is_active, list_rag_jobs
from business_logic.rag.namespace import (
    InvalidNamespaceError,
    default_namespace,
    slugify_namespace,
    validate_namespace,
)
from business_logic.rag.rag_agent_registry import get_agent, register_agent
from business_logic.rag.exceptions import RagJobNotFoundError
from database.models import RagAgent


def _make_job(db, user_id, *, namespace="tester_namespace", conversation_id=None, chars=5_000):
    return create_rag_job(
        db,
        rag_job_id=str(uuid.uuid4()),
        user_id=user_id,
        conversation_id=conversation_id,
        namespace=namespace,
        source_type="pasted_text",
        source_path="/tmp/nonexistent.txt",
        source_filename="notes.txt",
        char_count=chars,
        word_count=chars // 5,
        chunk_size=None,
        chunk_overlap=None,
    ).job


def _second_user(db) -> str:
    user_id = str(uuid.uuid4())
    db.execute(
        text("INSERT INTO users (user_id, username, email, password_hash) "
             "VALUES (:i, :u, :e, 'x')"),
        {"i": user_id, "u": f"other-{user_id[:8]}", "e": f"{user_id[:8]}@other.test"},
    )
    db.commit()
    return user_id


# --- naming -----------------------------------------------------------------

def test_slugify_strips_everything_unsafe():
    assert slugify_namespace("My   Research!! Notes") == "my_research_notes"
    assert slugify_namespace("../../etc/passwd") == "etc_passwd"
    assert slugify_namespace("  ") == ""


def test_default_is_derived_from_the_username():
    assert default_namespace("18Pratyus") == "18pratyus_namespace"


def test_default_falls_back_when_a_username_slugifies_to_nothing():
    assert default_namespace("!!!") == "user_namespace"


def test_a_namespace_must_be_long_enough_to_be_meaningful(db_session, seed_user):
    with pytest.raises(InvalidNamespaceError, match="at least"):
        validate_namespace(db_session, "ab", user_id=seed_user)


def test_a_namespace_taken_by_another_user_is_refused(db_session, seed_user):
    other = _second_user(db_session)
    db_session.add(
        RagAgent(
            rag_agent_id=str(uuid.uuid4()),
            user_id=other,
            agent_name="rag-agent-other",
            pinecone_index="test-index",
            pinecone_namespace="shared_name",
            embedding_model="gemini-embedding-001",
            embedding_dimension=768,
        )
    )
    db_session.commit()

    with pytest.raises(InvalidNamespaceError, match="already taken"):
        validate_namespace(db_session, "shared_name", user_id=seed_user)


def test_reusing_your_own_namespace_is_allowed(db_session, seed_user):
    """A second upload adds to the same knowledge base — the normal case, not
    a conflict."""
    db_session.add(
        RagAgent(
            rag_agent_id=str(uuid.uuid4()),
            user_id=seed_user,
            agent_name="rag-agent-me",
            pinecone_index="test-index",
            pinecone_namespace="my_own",
            embedding_model="gemini-embedding-001",
            embedding_dimension=768,
        )
    )
    db_session.commit()

    assert validate_namespace(db_session, "my_own", user_id=seed_user) == "my_own"


# --- job records ------------------------------------------------------------

def test_creating_a_job_stores_the_settings_that_will_be_used(db_session, seed_user):
    job = _make_job(db_session, seed_user, chars=15_000)

    assert job.status == "pending"
    assert job.progress_percent == 0
    # Resolved from the bucket table, not left as the None that was passed in —
    # what is stored must be what actually runs.
    assert (job.chunk_size, job.chunk_overlap) == (1_100, 130)
    assert job.embedding_dimension == 768


def test_requested_settings_are_clamped_before_being_stored(db_session, seed_user):
    job = create_rag_job(
        db_session,
        rag_job_id=str(uuid.uuid4()),
        user_id=seed_user,
        conversation_id=None,
        namespace="tester_namespace",
        source_type="pasted_text",
        source_path="/tmp/x.txt",
        source_filename="x.txt",
        char_count=4_000,
        word_count=800,
        chunk_size=99_999,   # far outside the bucket
        chunk_overlap=99_999,
        storage_mode="platform",
    ).job

    assert job.chunk_size == 900          # bucket max for 2k-5k
    assert job.chunk_overlap < job.chunk_size


def test_own_infrastructure_is_declared_but_refused(db_session, seed_user):
    """The enum, the column and the UI already speak in these terms so switching
    it on later is a feature flag — until then it is refused in one place."""
    with pytest.raises(RagStorageModeUnavailableError, match="coming soon"):
        create_rag_job(
            db_session,
            rag_job_id=str(uuid.uuid4()),
            user_id=seed_user,
            conversation_id=None,
            namespace="tester_namespace",
            source_type="pasted_text",
            source_path="/tmp/x.txt",
            source_filename="x.txt",
            char_count=1_000,
            word_count=200,
            chunk_size=None,
            chunk_overlap=None,
            storage_mode="own_infra",
        )


def test_jobs_are_only_readable_by_their_owner(db_session, seed_user):
    job = _make_job(db_session, seed_user)
    other = _second_user(db_session)

    assert get_rag_job(db_session, job.rag_job_id, seed_user).rag_job_id == job.rag_job_id
    # Not "403" — another user's job is indistinguishable from one that never existed.
    with pytest.raises(RagJobNotFoundError):
        get_rag_job(db_session, job.rag_job_id, other)


def test_listing_is_scoped_to_one_user(db_session, seed_user):
    _make_job(db_session, seed_user)
    other = _second_user(db_session)
    _make_job(db_session, other, namespace="other_namespace")

    assert len(list_rag_jobs(db_session, seed_user)) == 1


def test_active_covers_every_pre_completion_status(db_session, seed_user):
    job = _make_job(db_session, seed_user)
    for status in ("pending", "extracting", "chunking", "embedding"):
        job.status = status
        assert is_active(job)
    for status in ("completed", "failed"):
        job.status = status
        assert not is_active(job)


# --- the per-user agent -----------------------------------------------------

def test_a_completed_job_registers_the_users_agent(db_session, seed_user):
    job = _make_job(db_session, seed_user)
    agent = register_agent(db_session, job=job, username="tester", vectors_added=42)

    assert agent.agent_name == "rag-agent-tester"
    assert agent.vector_count == 42
    assert agent.pinecone_namespace == "tester_namespace"
    # The job now points at the agent it built, so history stays traceable.
    assert job.rag_agent_id == agent.rag_agent_id
    assert get_agent(db_session, seed_user).rag_agent_id == agent.rag_agent_id


def test_a_second_upload_adds_to_the_same_agent(db_session, seed_user):
    """One user has one knowledge base — that is the model the UI presents."""
    first = register_agent(
        db_session, job=_make_job(db_session, seed_user), username="tester", vectors_added=10
    )
    second = register_agent(
        db_session, job=_make_job(db_session, seed_user), username="tester", vectors_added=5
    )

    assert first.rag_agent_id == second.rag_agent_id
    assert second.vector_count == 15


def test_the_agent_pins_the_embedding_model_from_its_job(db_session, seed_user):
    """A question must be embedded by the same model that embedded the
    documents, so this must not drift when the platform default changes."""
    job = _make_job(db_session, seed_user)
    job.embedding_model = "some-older-model"
    job.embedding_dimension = 1_536
    db_session.commit()

    agent = register_agent(db_session, job=job, username="tester", vectors_added=1)
    assert (agent.embedding_model, agent.embedding_dimension) == ("some-older-model", 1_536)
