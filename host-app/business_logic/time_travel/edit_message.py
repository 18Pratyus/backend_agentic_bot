"""Point 6: editing a human message creates a sibling branch (not an
in-place overwrite) and prunes the old branch's descendants, then regenerates
the assistant reply as a new child of that sibling.

Hard-delete, no undo — an explicit product decision
(docs/PRODUCT_FLOWS_AND_SCHEMA.md flagged decision #4), not an oversight.
"""

import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session

from business_logic.conversation.get_conversation import get_owned_conversation_or_404
from business_logic.messaging.run_agent_turn import run_agent_turn
from business_logic.time_travel.prune_children import prune_children
from database.models import Message
from database.timestamps import now_sqlite_format


class MessageNotFoundError(Exception):
    def __init__(self, message_id: str):
        super().__init__(f"Message not found: {message_id}")
        self.message_id = message_id


class MessageNotEditableError(Exception):
    def __init__(self, message_id: str):
        super().__init__(f"Only human messages can be edited: {message_id}")
        self.message_id = message_id


@dataclass(frozen=True)
class EditMessageResult:
    edited_message: Message
    assistant_message: Message
    pruned_count: int


def edit_message(db: Session, user_id: str, message_id: str, new_content: str) -> EditMessageResult:
    original = db.get(Message, message_id)
    if original is None:
        raise MessageNotFoundError(message_id)
    if original.role != "human":
        raise MessageNotEditableError(message_id)

    # Ownership check happens via the message's own conversation — a message_id
    # is globally unique, so there's no separate conversation_id for a caller
    # to (mis)supply in the first place.
    conversation = get_owned_conversation_or_404(db, original.conversation_id, user_id)

    pruned_count = prune_children(db, message_id)

    sibling = Message(
        message_id=str(uuid.uuid4()),
        conversation_id=conversation.conversation_id,
        parent_message_id=original.parent_message_id,
        role="human",
        content=new_content,
        is_edited=True,
    )
    db.add(sibling)
    db.flush()

    conversation.active_leaf_message_id = sibling.message_id
    conversation.updated_at = now_sqlite_format()
    db.commit()
    db.refresh(sibling)

    # use_rag is left unset: a regenerated answer inherits the "only if asked"
    # default rather than a switch position from whenever the original was sent,
    # which is not recorded per message and may since have changed.
    turn = run_agent_turn(db, user_id, conversation, sibling.message_id)

    return EditMessageResult(
        edited_message=sibling, assistant_message=turn.message, pruned_count=pruned_count
    )
