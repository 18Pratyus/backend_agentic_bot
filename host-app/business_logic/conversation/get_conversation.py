from sqlalchemy.orm import Session

from business_logic.conversation.exceptions import (
    ConversationAccessDeniedError,
    ConversationNotFoundError,
)
from database.models import Conversation


def get_conversation(db: Session, conversation_id: str) -> Conversation | None:
    """Returns None on a miss — used by send_message to decide whether this
    is the lazy-create-on-first-message case. Use get_conversation_or_404 when
    the caller instead wants to fail loudly (e.g. edit/rewind on a real chat)."""
    return db.get(Conversation, conversation_id)


def get_conversation_or_404(db: Session, conversation_id: str) -> Conversation:
    conversation = get_conversation(db, conversation_id)
    if conversation is None:
        raise ConversationNotFoundError(conversation_id)
    return conversation


def get_owned_conversation_or_404(db: Session, conversation_id: str, user_id: str) -> Conversation:
    """Use this instead of get_conversation_or_404 anywhere the caller is
    about to read or mutate a specific user's data — every mutating business
    logic function (send_message, edit_message, toggle_agent_mode,
    compaction) should go through here rather than trusting a bare
    conversation_id from the request."""
    conversation = get_conversation_or_404(db, conversation_id)
    if conversation.user_id != user_id:
        raise ConversationAccessDeniedError(conversation_id)
    return conversation
