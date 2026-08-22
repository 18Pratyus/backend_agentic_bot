import uuid

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from business_logic.agent_mode.guard_action_when_off import GUIDANCE_MESSAGE
from business_logic.conversation.exceptions import ConversationAccessDeniedError
from business_logic.conversation.get_conversation import get_conversation_or_404
from business_logic.messaging import run_agent_turn as run_agent_turn_module
from business_logic.messaging.send_message import send_message


def _stub_llm(monkeypatch, response_text: str):
    fake_model = FakeListChatModel(responses=[response_text])
    monkeypatch.setattr(run_agent_turn_module, "get_chat_model", lambda provider_name: fake_model)
    return fake_model


def test_first_message_lazily_creates_conversation(db_session, seed_user, monkeypatch):
    _stub_llm(monkeypatch, "Hi, how can I help?")
    conversation_id = str(uuid.uuid4())

    result = send_message(db_session, seed_user, conversation_id, "hello", agent_mode_enabled=False)

    assert result.human_message.content == "hello"
    assert result.assistant_message.content == "Hi, how can I help?"
    assert result.human_message.parent_message_id is None
    assert result.assistant_message.parent_message_id == result.human_message.message_id

    conversation = get_conversation_or_404(db_session, conversation_id)
    assert conversation.active_leaf_message_id == result.assistant_message.message_id


def test_second_message_chains_onto_previous_leaf(db_session, seed_user, monkeypatch):
    _stub_llm(monkeypatch, "first reply")
    conversation_id = str(uuid.uuid4())
    first = send_message(db_session, seed_user, conversation_id, "hi", agent_mode_enabled=False)

    _stub_llm(monkeypatch, "second reply")
    second = send_message(db_session, seed_user, conversation_id, "follow up", agent_mode_enabled=False)

    assert second.human_message.parent_message_id == first.assistant_message.message_id


def test_agent_mode_off_blocks_action_request_without_calling_llm(db_session, seed_user, monkeypatch):
    def _fail_if_called(provider_name):
        raise AssertionError("LLM should not be called when the guard blocks the request")

    monkeypatch.setattr(run_agent_turn_module, "get_chat_model", _fail_if_called)

    result = send_message(
        db_session, seed_user, str(uuid.uuid4()), "please send an email for me", agent_mode_enabled=False
    )

    assert result.was_guided is True
    assert result.assistant_message.content == GUIDANCE_MESSAGE


def test_agent_mode_off_allows_plain_question_through_llm(db_session, seed_user, monkeypatch):
    _stub_llm(monkeypatch, "Paris is the capital of France.")

    result = send_message(
        db_session, seed_user, str(uuid.uuid4()), "what's the capital of France?", agent_mode_enabled=False
    )

    assert result.was_guided is False
    assert result.assistant_message.content == "Paris is the capital of France."


def test_rejects_sending_into_another_users_conversation(db_session, seed_user, monkeypatch):
    _stub_llm(monkeypatch, "hi")
    conversation_id = str(uuid.uuid4())
    send_message(db_session, seed_user, conversation_id, "hello", agent_mode_enabled=False)

    with pytest.raises(ConversationAccessDeniedError):
        send_message(db_session, "a-different-user", conversation_id, "sneaky message", agent_mode_enabled=False)
