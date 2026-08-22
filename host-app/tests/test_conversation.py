import uuid

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from business_logic.conversation.create_conversation import create_conversation
from business_logic.conversation.exceptions import ConversationNotFoundError
from business_logic.conversation.generate_title import generate_title
from business_logic.conversation.get_conversation import get_conversation, get_conversation_or_404
from business_logic.conversation.list_conversations import list_conversations


def test_create_conversation_persists_row(db_session, seed_user):
    conversation_id = str(uuid.uuid4())

    conversation = create_conversation(db_session, conversation_id, seed_user)

    assert conversation.conversation_id == conversation_id
    assert conversation.user_id == seed_user
    assert conversation.title is None
    assert get_conversation(db_session, conversation_id) is not None


def test_get_conversation_returns_none_when_missing(db_session):
    assert get_conversation(db_session, "does-not-exist") is None


def test_get_conversation_or_404_raises_when_missing(db_session):
    with pytest.raises(ConversationNotFoundError):
        get_conversation_or_404(db_session, "does-not-exist")


def test_list_conversations_excludes_archived_by_default(db_session, seed_user):
    visible = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    archived = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    archived.is_archived = True
    db_session.commit()

    results = list_conversations(db_session, seed_user)

    ids = {c.conversation_id for c in results}
    assert visible.conversation_id in ids
    assert archived.conversation_id not in ids


def test_generate_title_uses_llm_and_persists(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    fake_model = FakeListChatModel(responses=["Weather in Tokyo"])

    title = generate_title(
        db_session,
        fake_model,
        conversation.conversation_id,
        first_human_content="What's the weather like in Tokyo?",
        first_assistant_content="It's sunny and 22C in Tokyo right now.",
    )

    assert title == "Weather in Tokyo"
    refreshed = get_conversation_or_404(db_session, conversation.conversation_id)
    assert refreshed.title == "Weather in Tokyo"
