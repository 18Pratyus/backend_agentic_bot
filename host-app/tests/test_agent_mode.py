import uuid

import pytest

from business_logic.agent_mode.guard_action_when_off import GUIDANCE_MESSAGE, guard_action_when_off
from business_logic.agent_mode.toggle_agent_mode import toggle_agent_mode
from business_logic.conversation.create_conversation import create_conversation
from business_logic.conversation.exceptions import ConversationAccessDeniedError, ConversationNotFoundError


def test_toggle_agent_mode_flips_flag(db_session, seed_user):
    conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)
    assert conversation.agent_mode_default is False

    updated = toggle_agent_mode(db_session, seed_user, conversation.conversation_id, True)

    assert updated.agent_mode_default is True


def test_toggle_agent_mode_raises_when_conversation_missing(db_session, seed_user):
    with pytest.raises(ConversationNotFoundError):
        toggle_agent_mode(db_session, seed_user, "does-not-exist", True)


def test_toggle_agent_mode_raises_when_not_owner(db_session, seed_user):
    other_user_conversation = create_conversation(db_session, str(uuid.uuid4()), seed_user)

    with pytest.raises(ConversationAccessDeniedError):
        toggle_agent_mode(db_session, "someone-else", other_user_conversation.conversation_id, True)


def test_guard_allows_through_when_mode_on():
    assert guard_action_when_off(True, "send an email to my boss") is None


def test_guard_blocks_action_request_when_mode_off():
    result = guard_action_when_off(False, "please send an email to my boss")
    assert result == GUIDANCE_MESSAGE


def test_guard_allows_plain_question_when_mode_off():
    assert guard_action_when_off(False, "what's the capital of France?") is None
