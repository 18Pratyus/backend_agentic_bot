"""Confirms the ORM mapping actually agrees with the real schema: FK chains,
NOT NULL/CHECK constraints, and the active_leaf_message_id back-pointer all
behave the way business logic will rely on."""

import uuid

import pytest
from sqlalchemy.exc import IntegrityError

from database.models import Conversation, Message


def _make_conversation(user_id: str) -> Conversation:
    return Conversation(conversation_id=str(uuid.uuid4()), user_id=user_id)


def test_conversation_and_message_roundtrip(db_session, seed_user):
    conversation = _make_conversation(seed_user)
    db_session.add(conversation)
    db_session.flush()

    root_message = Message(
        message_id=str(uuid.uuid4()),
        conversation_id=conversation.conversation_id,
        parent_message_id=None,
        role="human",
        content="hello",
    )
    db_session.add(root_message)
    db_session.flush()

    reply = Message(
        message_id=str(uuid.uuid4()),
        conversation_id=conversation.conversation_id,
        parent_message_id=root_message.message_id,
        role="assistant",
        content="hi there",
    )
    db_session.add(reply)
    db_session.flush()

    conversation.active_leaf_message_id = reply.message_id
    db_session.commit()

    fetched = db_session.get(Conversation, conversation.conversation_id)
    assert fetched.active_leaf_message_id == reply.message_id
    assert len(fetched.messages) == 2
    assert fetched.created_at is not None, "DB-side DEFAULT (datetime('now')) should have filled this"


def test_message_role_check_constraint_rejects_invalid_role(db_session, seed_user):
    conversation = _make_conversation(seed_user)
    db_session.add(conversation)
    db_session.flush()

    bad_message = Message(
        message_id=str(uuid.uuid4()),
        conversation_id=conversation.conversation_id,
        role="bot",  # only 'human'/'assistant' allowed
        content="should fail",
    )
    db_session.add(bad_message)

    with pytest.raises(IntegrityError):
        db_session.flush()


def test_message_requires_existing_conversation(db_session):
    orphan_message = Message(
        message_id=str(uuid.uuid4()),
        conversation_id=str(uuid.uuid4()),  # no such conversation
        role="human",
        content="orphan",
    )
    db_session.add(orphan_message)

    with pytest.raises(IntegrityError):
        db_session.flush()
