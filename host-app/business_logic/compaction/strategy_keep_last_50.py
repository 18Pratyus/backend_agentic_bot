"""Strategy 2/3: drop the oldest half from active context. No summarization,
no new message — this one is literally just moving context_start_message_id
forward to the midpoint of the current active window. Nothing is deleted.
"""

from dataclasses import dataclass

from sqlalchemy.orm import Session

from business_logic.messaging.build_context_from_leaf import get_message_chain
from database.models import Conversation
from database.timestamps import now_sqlite_format


@dataclass(frozen=True)
class CompactionOutcome:
    new_context_start_message_id: str
    messages_before_count: int
    tokens_before: int
    tokens_after: int


def apply_keep_last_50pct(db: Session, conversation: Conversation) -> CompactionOutcome:
    chain = get_message_chain(
        db, conversation.active_leaf_message_id, conversation.context_start_message_id
    )
    if not chain:
        raise ValueError("No messages in the active window to compact")
    tokens_before = sum(message.token_count or 0 for message in chain)

    midpoint = len(chain) // 2
    kept = chain[midpoint:] or chain  # nothing to drop on a chain too short to halve
    new_start = kept[0]

    conversation.context_start_message_id = new_start.message_id
    conversation.context_token_count = sum(message.token_count or 0 for message in kept)
    conversation.updated_at = now_sqlite_format()
    db.commit()

    return CompactionOutcome(
        new_context_start_message_id=new_start.message_id,
        messages_before_count=len(chain),
        tokens_before=tokens_before,
        tokens_after=conversation.context_token_count,
    )
