"""The Self-RAG HTTP layer: auth, schemas, and the exception -> status mapping.

Business logic correctness lives in the other rag test files. This checks that
main.py's wiring works over HTTP, and — the part that matters most — that every
route refuses an unauthenticated caller and scopes what it returns to the
authenticated user.

The MCP server and the embedding provider are NOT reached: measure_staged_source
is stubbed. Those are covered by the live end-to-end run, not by unit tests that
would otherwise cost money and network on every commit.
"""

import io
import uuid

import jwt as pyjwt
import pytest
from fastapi.testclient import TestClient

import api.rag_routes as rag_routes_module
from business_logic.rag.measure_source import SourceMeasurements
from business_logic.rag.rag_agent_registry import register_agent
from database.models import RagJob
from database.session import get_db
from main import app


@pytest.fixture
def client(db_session, monkeypatch):
    def _get_db_override():
        yield db_session

    app.dependency_overrides[get_db] = _get_db_override

    # Stand in for the RAG MCP server: report the real length of what was
    # staged, without spawning a subprocess or calling an embedding provider.
    def _fake_measure(*, rag_job_id, file_path, source_name):
        from pathlib import Path

        text = Path(file_path).read_text(encoding="utf-8", errors="replace")
        return SourceMeasurements(char_count=len(text), word_count=len(text.split()))

    monkeypatch.setattr(rag_routes_module, "measure_staged_source", _fake_measure)
    # Building is dispatched to a background thread in production; here we only
    # assert that a job was accepted and recorded.
    monkeypatch.setattr(rag_routes_module.job_runner, "submit_job", lambda job_id: None)

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.pop(get_db, None)


def _auth_header(user_id: str) -> dict:
    token = pyjwt.encode({"sub": user_id, "username": "tester"}, "test-secret-value", algorithm="HS256")
    return {"Authorization": f"Bearer {token}"}


# --- auth -------------------------------------------------------------------

@pytest.mark.parametrize(
    "method,path",
    [
        ("post", "/rag/plan"),
        ("post", "/rag/jobs"),
        ("get", "/rag/status"),
        ("get", "/rag/jobs/some-id"),
    ],
)
def test_every_rag_route_requires_auth(client, method, path):
    assert getattr(client, method)(path).status_code == 401


# --- planning ---------------------------------------------------------------

def test_plan_returns_recommendations_and_their_bounds(client, seed_user):
    response = client.post(
        "/rag/plan",
        json={"text": "word " * 800, "source_type": "file_upload"},
        headers=_auth_header(seed_user),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["chunk_size_min"] <= body["chunk_size"] <= body["chunk_size_max"]
    assert body["chunk_overlap"] < body["chunk_size"]
    assert body["estimated_chunks"] >= 1
    # Pre-fills the namespace box, so the user never has to invent one.
    assert body["suggested_namespace"].endswith("_namespace")


def test_oversized_paste_is_a_400_with_a_message_worth_showing(client, seed_user):
    response = client.post(
        "/rag/plan",
        json={"text": "x" * 5_000, "source_type": "pasted_text"},
        headers=_auth_header(seed_user),
    )

    assert response.status_code == 400
    assert "4,000" in response.json()["detail"]


# --- building ---------------------------------------------------------------

def test_pasted_text_creates_an_accepted_job(client, seed_user, db_session):
    response = client.post(
        "/rag/jobs",
        data={
            "namespace": "tester_namespace",
            "source_type": "pasted_text",
            "pasted_text": "Some notes worth remembering. " * 20,
            "chunk_size": "0",
            "chunk_overlap": "0",
        },
        headers=_auth_header(seed_user),
    )

    assert response.status_code == 202  # accepted, not finished
    job_id = response.json()["rag_job_id"]

    job = db_session.get(RagJob, job_id)
    assert job.status == "pending"
    assert job.source_type == "pasted_text"
    assert job.chunk_size and job.chunk_overlap < job.chunk_size


def test_uploading_a_txt_file_creates_a_job(client, seed_user, db_session):
    response = client.post(
        "/rag/jobs",
        data={"namespace": "tester_namespace", "source_type": "file_upload",
              "chunk_size": "0", "chunk_overlap": "0"},
        files={"file": ("notes.txt", io.BytesIO(b"Hello there. " * 100), "text/plain")},
        headers=_auth_header(seed_user),
    )

    assert response.status_code == 202
    job = db_session.get(RagJob, response.json()["rag_job_id"])
    assert job.source_filename == "notes.txt"


def test_an_unsupported_file_type_is_refused(client, seed_user):
    response = client.post(
        "/rag/jobs",
        data={"namespace": "tester_namespace", "source_type": "file_upload",
              "chunk_size": "0", "chunk_overlap": "0"},
        files={"file": ("report.docx", io.BytesIO(b"nope"), "application/msword")},
        headers=_auth_header(seed_user),
    )

    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


def test_own_infrastructure_is_refused_as_coming_soon(client, seed_user):
    # Long enough to clear MIN_PASTED_CHARS: the point of this test is the
    # storage mode, and text below the minimum is rejected before the flow
    # ever reaches that check.
    response = client.post(
        "/rag/jobs",
        data={"namespace": "tester_namespace", "source_type": "pasted_text",
              "pasted_text": "hello there " * 60, "storage_mode": "own_infra",
              "chunk_size": "0", "chunk_overlap": "0"},
        headers=_auth_header(seed_user),
    )

    assert response.status_code == 400
    assert "coming soon" in response.json()["detail"]


# --- status -----------------------------------------------------------------

def test_status_reports_no_knowledge_base_before_one_is_built(client, seed_user):
    body = client.get("/rag/status", headers=_auth_header(seed_user)).json()

    assert body["has_knowledge_base"] is False
    assert body["agent"] is None
    assert body["jobs"] == []


def test_status_reports_the_agent_once_a_build_has_completed(client, seed_user, db_session):
    job_id = client.post(
        "/rag/jobs",
        data={"namespace": "tester_namespace", "source_type": "pasted_text",
              "pasted_text": "notes " * 100, "chunk_size": "0", "chunk_overlap": "0"},
        headers=_auth_header(seed_user),
    ).json()["rag_job_id"]

    register_agent(db_session, job=db_session.get(RagJob, job_id),
                   username="tester", vectors_added=7)

    body = client.get("/rag/status", headers=_auth_header(seed_user)).json()
    assert body["has_knowledge_base"] is True
    assert body["agent"]["vector_count"] == 7
    assert body["agent"]["embedding_dimension"] == 768
    assert body["suggested_namespace"] == "tester_namespace"


def test_another_users_job_is_not_readable(client, seed_user, db_session):
    from sqlalchemy import text as sql_text

    job_id = client.post(
        "/rag/jobs",
        data={"namespace": "tester_namespace", "source_type": "pasted_text",
              "pasted_text": "notes " * 100, "chunk_size": "0", "chunk_overlap": "0"},
        headers=_auth_header(seed_user),
    ).json()["rag_job_id"]

    other = str(uuid.uuid4())
    db_session.execute(
        sql_text("INSERT INTO users (user_id, username, email, password_hash) "
                 "VALUES (:i, :u, :e, 'x')"),
        {"i": other, "u": "other", "e": "other@test.test"},
    )
    db_session.commit()

    assert client.get(f"/rag/jobs/{job_id}", headers=_auth_header(other)).status_code == 404
