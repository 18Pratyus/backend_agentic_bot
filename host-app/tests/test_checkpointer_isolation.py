"""The DB (parent_message_id chain) is the single source of truth for what
the model sees. LangGraph's checkpointer persists state per thread_id and
merges new messages into whatever it already held, so without an explicit
reset each turn it silently re-injects history the DB no longer considers
part of the active context.

That is not academic: it made an edited message (point 6) still answer from
the pruned message's content, because the pruned text survived in the
checkpoint even after being deleted from the database.
"""

import uuid

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import SystemMessage

from business_logic.conversation.create_conversation import create_conversation
from business_logic.messaging import run_agent_turn as run_agent_turn_module
from business_logic.messaging.send_message import send_message
from business_logic.time_travel.edit_message import edit_message


def _recording_model(responses: list[str], sink: list[list]):
    """A fake model that captures the exact message list each call receives."""

    class RecordingChatModel(FakeListChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            sink.append(list(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    return RecordingChatModel(responses=responses)


def test_edited_message_does_not_leak_pruned_history_into_model_context(
    db_session, seed_user, monkeypatch
):
    calls: list[list] = []
    model = _recording_model(["ok", "ok", "ok"], calls)
    monkeypatch.setattr(run_agent_turn_module, "get_chat_model", lambda provider_name: model)

    conversation_id = str(uuid.uuid4())
    first = send_message(
        db_session, seed_user, conversation_id, "my name is Pratyus", agent_mode_enabled=False
    )

    edit_message(db_session, seed_user, first.human_message.message_id, "what is my name?")

    contents_seen_on_edit_turn = [str(m.content) for m in calls[-1]]
    assert "what is my name?" in contents_seen_on_edit_turn
    assert "my name is Pratyus" not in contents_seen_on_edit_turn, (
        "pruned message leaked back in from the checkpointer"
    )


def test_each_turn_sees_exactly_the_db_chain_no_duplicates(db_session, seed_user, monkeypatch):
    calls: list[list] = []
    model = _recording_model(["r1", "r2", "r3"], calls)
    monkeypatch.setattr(run_agent_turn_module, "get_chat_model", lambda provider_name: model)

    conversation_id = str(uuid.uuid4())
    send_message(db_session, seed_user, conversation_id, "one", agent_mode_enabled=False)
    send_message(db_session, seed_user, conversation_id, "two", agent_mode_enabled=False)
    send_message(db_session, seed_user, conversation_id, "three", agent_mode_enabled=False)

    # The identity system prompt now leads every turn (llm/prompts.py). Dropped
    # by type rather than by slicing off index 0, so this keeps asserting that
    # the conversation chain itself is exact.
    third_turn = [str(m.content) for m in calls[-1] if not isinstance(m, SystemMessage)]

    # Exactly: one, r1, two, r2, three — no repeats from checkpointer merges.
    assert third_turn == ["one", "r1", "two", "r2", "three"]
