import uuid

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from business_logic.compaction.check_threshold import context_usage_percent, needs_compaction
from business_logic.compaction.run_compaction import (
    UnknownCompactionStrategyError,
    UnknownTriggerTypeError,
    run_compaction,
)
from business_logic.compaction.strategy_keep_last_50 import apply_keep_last_50pct
from business_logic.compaction.strategy_summarize_all import apply_summarize_all
from business_logic.compaction.strategy_summarize_old60 import apply_summarize_old60_keep_new40
from business_logic.conversation.create_conversation import create_conversation
from business_logic.messaging.build_context_from_leaf import build_context_from_leaf, get_message_chain
from database.models import CompactionEvent, Message
from llm.count_tokens import count_tokens


def _add_chain(db, conversation, count):
    """Creates `count` linear messages (alternating human/assistant) chained
    onto the conversation's current leaf, returns them oldest-first."""
    parent_id = conversation.active_leaf_message_id
    created = []
    for i in range(count):
        role = "human" if i % 2 == 0 else "assistant"
        content = f"message {i}"
        message = Message(
            message_id=str(uuid.uuid4()),
            conversation_id=conversation.conversation_id,
            parent_message_id=parent_id,
            role=role,
            content=content,
            token_count=count_tokens(content),
        )
        db.add(message)
        db.flush()
        parent_id = message.message_id
        created.append(message)

    conversation.active_leaf_message_id = parent_id
    conversation.context_token_count = sum(m.token_count for m in created)
    db.commit()
    for message in created:
        db.refresh(message)
    db.refresh(conversation)
    return created


def test_needs_compaction_threshold():
    assert needs_compaction(110_000, model_max_tokens=128_000) is True  # > 80% of 128k
    assert needs_compaction(50_000, model_max_tokens=128_000) is False


def test_context_usage_percent():
    assert context_usage_percent(64_000, model_max_tokens=128_000) == 50.0
    assert context_usage_percent(999_999, model_max_tokens=128_000) == 100.0


def test_apply_summarize_all_collapses_everything(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    _add_chain(db_session, conversation, 10)

    fake_model = FakeListChatModel(responses=["Summary of the whole chat"])
    outcome = apply_summarize_all(db_session, fake_model, conversation)

    assert outcome.messages_before_count == 10
    assert outcome.summary_message.content == "Summary of the whole chat"
    assert outcome.summary_message.message_kind == "summary"

    db_session.refresh(conversation)
    assert conversation.context_start_message_id == outcome.summary_message.message_id
    assert conversation.active_leaf_message_id == outcome.summary_message.message_id

    context = build_context_from_leaf(
        db_session, conversation.active_leaf_message_id, conversation.context_start_message_id
    )
    assert len(context) == 1
    assert context[0].content == "Summary of the whole chat"


def test_apply_keep_last_50pct_drops_oldest_half(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    chain = _add_chain(db_session, conversation, 10)
    expected_kept_content = [m.content for m in chain[5:]]

    outcome = apply_keep_last_50pct(db_session, conversation)

    assert outcome.messages_before_count == 10
    assert outcome.new_context_start_message_id == chain[5].message_id

    db_session.refresh(conversation)
    context = get_message_chain(
        db_session, conversation.active_leaf_message_id, conversation.context_start_message_id
    )
    assert [m.content for m in context] == expected_kept_content


def test_apply_summarize_old60_keeps_newest_40_verbatim(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    chain = _add_chain(db_session, conversation, 10)
    expected_kept_content = [m.content for m in chain[6:]]  # ceil(10*0.6) = 6 summarized, 4 kept

    fake_model = FakeListChatModel(responses=["Summary of oldest 60%"])
    outcome = apply_summarize_old60_keep_new40(db_session, fake_model, conversation)

    assert outcome.summary_message.message_kind == "summary"
    assert outcome.summary_message.content == "Summary of oldest 60%"

    db_session.refresh(conversation)
    context = build_context_from_leaf(
        db_session, conversation.active_leaf_message_id, conversation.context_start_message_id
    )
    assert context[0].content == "Summary of oldest 60%"
    assert [m.content for m in context[1:]] == expected_kept_content


def test_run_compaction_logs_event(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    _add_chain(db_session, conversation, 10)
    fake_model = FakeListChatModel(responses=["Summary"])

    result = run_compaction(db_session, fake_model, conversation, "summarize_all", "manual")

    event = db_session.get(CompactionEvent, result.compaction_event_id)
    assert event is not None
    assert event.strategy == "summarize_all"
    assert event.trigger_type == "manual"
    assert event.messages_before_count == 10


def test_run_compaction_rejects_unknown_strategy(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    _add_chain(db_session, conversation, 4)
    fake_model = FakeListChatModel(responses=["x"])

    with pytest.raises(UnknownCompactionStrategyError):
        run_compaction(db_session, fake_model, conversation, "not_a_real_strategy", "manual")


def test_run_compaction_rejects_unknown_trigger_type(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    _add_chain(db_session, conversation, 4)
    fake_model = FakeListChatModel(responses=["x"])

    with pytest.raises(UnknownTriggerTypeError):
        run_compaction(db_session, fake_model, conversation, "keep_last_50pct", "not_a_real_trigger")
