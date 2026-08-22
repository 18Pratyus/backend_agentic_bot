"""Shared test fixtures. Every fixture here runs against an isolated
in-memory SQLite database (database/schema_sql.py) — never the real shared
db/agentbot.db. Business logic functions take a Session as a parameter
specifically so tests can hand them this in-memory one.
"""

import os
import uuid

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

# Settings.jwt_access_secret has no default (by design — it must match
# Next.js exactly in real use), so it has to exist before ANYTHING gets
# imported: main.py reads settings at module level, and pytest imports
# conftest.py before it collects test modules, so this line running here —
# not inside a fixture — is what makes `from main import app` at the top of
# a test file work at all. The value is constant across every test, so
# there's nothing to vary per-test and no need to clear caches between tests.
os.environ.setdefault("JWT_ACCESS_SECRET", "test-secret-value")
# Same reasoning: pin every setting a test asserts a specific value for, so
# tests stay deterministic regardless of what secret/.env happens to say
# locally. (This one bit us for real — changing DEFAULT_LLM_PROVIDER in the
# real .env to unblock live testing broke two hardcoded-"ollama" tests.)
os.environ.setdefault("DEFAULT_LLM_PROVIDER", "ollama")

from database.schema_sql import SCHEMA_SQL  # noqa: E402


@pytest.fixture
def db_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.close()

    raw = engine.raw_connection()
    raw.executescript(SCHEMA_SQL)
    raw.commit()
    raw.close()

    yield engine
    engine.dispose()


@pytest.fixture
def db_session(db_engine) -> Session:
    session = Session(bind=db_engine, future=True)
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def seed_user(db_session) -> str:
    """Inserts one row directly (bypassing the ORM, which treats users as
    read-only) and returns its user_id."""
    user_id = str(uuid.uuid4())
    db_session.execute(
        text(
            "INSERT INTO users (user_id, username, email, password_hash) "
            "VALUES (:user_id, :username, :email, :password_hash)"
        ),
        {
            "user_id": user_id,
            "username": f"tester-{user_id[:8]}",
            "email": f"{user_id[:8]}@example.test",
            "password_hash": "not-a-real-hash",
        },
    )
    db_session.commit()
    return user_id
