import uuid

from business_logic.conversation.create_conversation import create_conversation
from business_logic.messaging.build_context_from_leaf import build_context_from_leaf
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


def test_returns_empty_list_when_leaf_is_none(db_session):
    assert build_context_from_leaf(db_session, None) == []


def test_walks_full_chain_oldest_first(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    m1 = _add_message(db_session, conversation.conversation_id, None, "human", "hello")
    m2 = _add_message(db_session, conversation.conversation_id, m1.message_id, "assistant", "hi there")
    m3 = _add_message(db_session, conversation.conversation_id, m2.message_id, "human", "how are you")

    context = build_context_from_leaf(db_session, m3.message_id)

    assert [m.content for m in context] == ["hello", "hi there", "how are you"]
    assert context[0].type == "human"
    assert context[1].type == "ai"


def test_stops_at_boundary_message_for_compaction(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    m1 = _add_message(db_session, conversation.conversation_id, None, "human", "old message")
    m2 = _add_message(db_session, conversation.conversation_id, m1.message_id, "assistant", "summary of earlier chat")
    m3 = _add_message(db_session, conversation.conversation_id, m2.message_id, "human", "new question")

    context = build_context_from_leaf(db_session, m3.message_id, stop_at_message_id=m2.message_id)

    assert [m.content for m in context] == ["summary of earlier chat", "new question"]
