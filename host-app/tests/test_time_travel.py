import uuid

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from sqlalchemy import select

from business_logic.conversation.create_conversation import create_conversation
from business_logic.conversation.exceptions import ConversationAccessDeniedError
from business_logic.messaging import run_agent_turn as run_agent_turn_module
from business_logic.time_travel.edit_message import (
    MessageNotEditableError,
    MessageNotFoundError,
    edit_message,
)
from business_logic.time_travel.prune_children import prune_children
from database.models import Message


def _add_message(db, conversation_id, parent_id, role, content):
    message = Message(
        message_id=str(uuid.uuid4()),
        conversation_id=conversation_id,
        parent_message_id=parent_id,
        role=role,
        content=content,
    )
    db.add(message)
    db.commit()
    db.refresh(message)
    return message


def _stub_llm(monkeypatch, response_text: str):
    fake_model = FakeListChatModel(responses=[response_text])
    monkeypatch.setattr(run_agent_turn_module, "get_chat_model", lambda provider_name: fake_model)


def test_prune_children_cascades_through_grandchildren(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    root = _add_message(db_session, conversation.conversation_id, None, "human", "root")
    child = _add_message(db_session, conversation.conversation_id, root.message_id, "assistant", "child")
    grandchild = _add_message(db_session, conversation.conversation_id, child.message_id, "human", "grandchild")
    root_id, child_id, grandchild_id = root.message_id, child.message_id, grandchild.message_id

    pruned_count = prune_children(db_session, root_id)

    assert pruned_count == 1  # only direct children counted; cascade handles the rest
    remaining_ids = set(db_session.execute(select(Message.message_id)).scalars().all())
    assert remaining_ids == {root_id}
    assert child_id not in remaining_ids
    assert grandchild_id not in remaining_ids


def test_prune_children_returns_zero_for_leaf_message(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    leaf = _add_message(db_session, conversation.conversation_id, None, "human", "only message")

    assert prune_children(db_session, leaf.message_id) == 0


def test_edit_message_branches_prunes_and_regenerates(db_session, seed_user, monkeypatch):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    root = _add_message(db_session, conversation.conversation_id, None, "human", "what's 2+2?")
    old_reply = _add_message(db_session, conversation.conversation_id, root.message_id, "assistant", "4")
    root_id, old_reply_id = root.message_id, old_reply.message_id

    _stub_llm(monkeypatch, "5")
    result = edit_message(db_session, seed_user, root_id, "what's 2+3?")

    assert result.edited_message.content == "what's 2+3?"
    assert result.edited_message.parent_message_id is None  # same parent as the original root
    assert result.edited_message.is_edited is True
    assert result.assistant_message.content == "5"
    assert result.assistant_message.parent_message_id == result.edited_message.message_id
    assert result.pruned_count == 1

    remaining_ids = set(db_session.execute(select(Message.message_id)).scalars().all())
    assert old_reply_id not in remaining_ids  # old branch pruned
    assert root_id in remaining_ids  # original message itself is kept, just not the active leaf

    db_session.refresh(conversation)
    assert conversation.active_leaf_message_id == result.assistant_message.message_id


def test_edit_message_raises_for_unknown_message(db_session, seed_user):
    with pytest.raises(MessageNotFoundError):
        edit_message(db_session, seed_user, "nope", "new content")


def test_edit_message_rejects_editing_assistant_message(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    root = _add_message(db_session, conversation.conversation_id, None, "human", "hi")
    reply = _add_message(db_session, conversation.conversation_id, root.message_id, "assistant", "hello")

    with pytest.raises(MessageNotEditableError):
        edit_message(db_session, seed_user, reply.message_id, "hello?")


def test_edit_message_rejects_editing_another_users_conversation(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    root = _add_message(db_session, conversation.conversation_id, None, "human", "hi")

    with pytest.raises(ConversationAccessDeniedError):
        edit_message(db_session, "a-different-user", root.message_id, "hijacked?")
