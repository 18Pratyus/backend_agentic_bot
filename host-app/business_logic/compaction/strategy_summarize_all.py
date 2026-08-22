"""Strategy 1/3: collapse the entire active window into one summary message.
Full history stays in the DB and stays scrollable — only what gets sent to
the LLM going forward changes. Nothing is deleted; context_start_message_id
and active_leaf_message_id both move to the new summary node.
"""

import uuid
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy.orm import Session

from business_logic.compaction.summarize_messages import summarize_messages
from business_logic.messaging.build_context_from_leaf import build_context_from_leaf, get_message_chain
from database.models import Conversation, Message
from database.timestamps import now_sqlite_format
from llm.count_tokens import count_tokens


@dataclass(frozen=True)
class CompactionOutcome:
    summary_message: Message
    messages_before_count: int
    tokens_before: int
    tokens_after: int


def apply_summarize_all(
    db: Session, chat_model: BaseChatModel, conversation: Conversation
) -> CompactionOutcome:
    chain = get_message_chain(
        db, conversation.active_leaf_message_id, conversation.context_start_message_id
    )
    tokens_before = sum(message.token_count or 0 for message in chain)

    as_langchain = build_context_from_leaf(
        db, conversation.active_leaf_message_id, conversation.context_start_message_id
    )
    summary_text = summarize_messages(chat_model, as_langchain)
    summary_tokens = count_tokens(summary_text)

    summary_message = Message(
        message_id=str(uuid.uuid4()),
        conversation_id=conversation.conversation_id,
        parent_message_id=conversation.active_leaf_message_id,
        role="assistant",
        message_kind="summary",
        content=summary_text,
        token_count=summary_tokens,
    )
    db.add(summary_message)
    db.flush()

    conversation.context_start_message_id = summary_message.message_id
    conversation.active_leaf_message_id = summary_message.message_id
    conversation.context_token_count = summary_tokens
    conversation.updated_at = now_sqlite_format()
    db.commit()
    db.refresh(summary_message)

    return CompactionOutcome(
        summary_message=summary_message,
        messages_before_count=len(chain),
        tokens_before=tokens_before,
        tokens_after=summary_tokens,
    )
