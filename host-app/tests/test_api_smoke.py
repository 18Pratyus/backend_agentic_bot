"""End-to-end smoke test of the HTTP layer itself: auth, routing, request/
response schemas, and the exception -> status code mapping. Business logic
correctness is already covered by the other test files — this only checks
that main.py's wiring actually works when driven over HTTP.
"""

import uuid

import jwt as pyjwt
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import api.chat_routes as chat_routes_module
import business_logic.messaging.run_agent_turn as run_agent_turn_module
from database.session import get_db
from main import app


@pytest.fixture
def client(db_session, monkeypatch):
    def _get_db_override():
        yield db_session

    app.dependency_overrides[get_db] = _get_db_override

    fake_model = FakeListChatModel(responses=["Hi there!"])
    monkeypatch.setattr(run_agent_turn_module, "get_chat_model", lambda provider_name: fake_model)

    # The title-generation background task runs *after* the response is sent
    # (outside FastAPI's DI, per Starlette's model) and legitimately opens its
    # own DB session in production — which means it bypasses the get_db
    # override above and would hit the REAL shared db/agentbot.db here.
    # Title generation itself is already covered by test_conversation.py;
    # no-op it so this HTTP-layer test can't ever write into that file.
    monkeypatch.setattr(chat_routes_module, "_title_this_conversation_in_background", lambda *a, **k: None)

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.pop(get_db, None)


def _auth_header(user_id: str) -> dict:
    token = pyjwt.encode({"sub": user_id, "username": "tester"}, "test-secret-value", algorithm="HS256")
    return {"Authorization": f"Bearer {token}"}


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200


def test_send_message_requires_auth(client):
    response = client.post(
        "/chat/send", json={"conversation_id": str(uuid.uuid4()), "content": "hi", "agent_mode_enabled": False}
    )
    assert response.status_code == 401


def test_send_message_round_trip(client, seed_user):
    conversation_id = str(uuid.uuid4())

    response = client.post(
        "/chat/send",
        json={"conversation_id": conversation_id, "content": "hello there", "agent_mode_enabled": False},
        headers=_auth_header(seed_user),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["human_message"]["content"] == "hello there"
    assert body["assistant_message"]["content"] == "Hi there!"
    assert body["conversation"]["conversation_id"] == conversation_id


def test_list_conversations_only_returns_own(client, seed_user, db_session):
    conversation_id = str(uuid.uuid4())
    client.post(
        "/chat/send",
        json={"conversation_id": conversation_id, "content": "hello", "agent_mode_enabled": False},
        headers=_auth_header(seed_user),
    )

    other_user_id = str(uuid.uuid4())
    from sqlalchemy import text

    db_session.execute(
        text(
            "INSERT INTO users (user_id, username, email, password_hash) "
            "VALUES (:id, :u, :e, :p)"
        ),
        {"id": other_user_id, "u": "other", "e": "other@example.test", "p": "x"},
    )
    db_session.commit()

    response = client.get("/conversations", headers=_auth_header(other_user_id))
    assert response.status_code == 200
    assert response.json() == []


def test_cannot_toggle_agent_mode_on_another_users_conversation(client, seed_user):
    conversation_id = str(uuid.uuid4())
    client.post(
        "/chat/send",
        json={"conversation_id": conversation_id, "content": "hello", "agent_mode_enabled": False},
        headers=_auth_header(seed_user),
    )

    response = client.patch(
        f"/conversations/{conversation_id}/agent-mode",
        json={"enabled": True},
        headers=_auth_header("a-different-user"),
    )
    assert response.status_code == 404


def test_messages_endpoint_returns_active_path_not_dead_branches(client, seed_user):
    """After an edit, the original message survives as a dead branch — it must
    not come back from this endpoint alongside its replacement."""
    conversation_id = str(uuid.uuid4())
    send = client.post(
        "/chat/send",
        json={"conversation_id": conversation_id, "content": "original question", "agent_mode_enabled": False},
        headers=_auth_header(seed_user),
    ).json()
    original_message_id = send["human_message"]["message_id"]

    client.post(
        f"/chat/messages/{original_message_id}/edit",
        json={"content": "edited question"},
        headers=_auth_header(seed_user),
    )

    messages = client.get(
        f"/conversations/{conversation_id}/messages", headers=_auth_header(seed_user)
    ).json()

    contents = [m["content"] for m in messages]
    assert "edited question" in contents
    assert "original question" not in contents


def test_llm_provider_settings_round_trip(client, seed_user):
    get_response = client.get("/settings/llm-provider", headers=_auth_header(seed_user))
    assert get_response.status_code == 200
    assert get_response.json()["provider"] == "ollama"

    put_response = client.put(
        "/settings/llm-provider", json={"provider": "gemini"}, headers=_auth_header(seed_user)
    )
    assert put_response.status_code == 200
    assert put_response.json()["provider"] == "gemini"

    bad_response = client.put(
        "/settings/llm-provider", json={"provider": "not-a-provider"}, headers=_auth_header(seed_user)
    )
    assert bad_response.status_code == 400
