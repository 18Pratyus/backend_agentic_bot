"""Strategy 3/3: summarize the oldest 60% of the active window into one
message, keep the newest 40% verbatim.

The first kept message's parent_message_id is re-pointed at the new summary
node — necessary because build_context_from_leaf finds context_start_message_id
by walking parent links, so the summary has to actually sit in that chain,
not float off to the side. Nothing is deleted, only that one pointer changes.
"""

import math
import uuid
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy.orm import Session

from business_logic.compaction.summarize_messages import summarize_messages
from business_logic.messaging.build_context_from_leaf import get_message_chain, to_langchain_message
from database.models import Conversation, Message
from database.timestamps import now_sqlite_format
from llm.count_tokens import count_tokens


@dataclass(frozen=True)
class CompactionOutcome:
    summary_message: Message
    messages_before_count: int
    tokens_before: int
    tokens_after: int


def apply_summarize_old60_keep_new40(
    db: Session, chat_model: BaseChatModel, conversation: Conversation
) -> CompactionOutcome:
    chain = get_message_chain(
        db, conversation.active_leaf_message_id, conversation.context_start_message_id
    )
    if len(chain) < 2:
        raise ValueError("Need at least 2 messages in the active window for a 60/40 split")
    tokens_before = sum(message.token_count or 0 for message in chain)

    split_index = math.ceil(len(chain) * 0.6)
    split_index = min(max(split_index, 1), len(chain) - 1)  # keep >=1 old, >=1 new
    old_segment = chain[:split_index]
    new_segment = chain[split_index:]

    summary_text = summarize_messages(chat_model, [to_langchain_message(m) for m in old_segment])
    summary_tokens = count_tokens(summary_text)

    summary_message = Message(
        message_id=str(uuid.uuid4()),
        conversation_id=conversation.conversation_id,
        parent_message_id=old_segment[0].parent_message_id,
        role="assistant",
        message_kind="summary",
        content=summary_text,
        token_count=summary_tokens,
    )
    db.add(summary_message)
    db.flush()

    first_kept = new_segment[0]
    first_kept.parent_message_id = summary_message.message_id

    conversation.context_start_message_id = summary_message.message_id
    conversation.context_token_count = summary_tokens + sum(
        message.token_count or 0 for message in new_segment
    )
    conversation.updated_at = now_sqlite_format()
    db.commit()
    db.refresh(summary_message)

    return CompactionOutcome(
        summary_message=summary_message,
        messages_before_count=len(chain),
        tokens_before=tokens_before,
        tokens_after=conversation.context_token_count,
    )
