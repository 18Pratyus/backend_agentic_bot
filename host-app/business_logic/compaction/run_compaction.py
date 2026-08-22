"""Single entry point the compaction API route calls: dispatches to one of
the 3 strategies (point 7), then logs the result to compaction_events — an
audit trail today, and per the docs a personalization signal later (e.g. a
user who always picks manual keep_last_50pct could get that as their default).
"""

import uuid
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy.orm import Session

from business_logic.compaction.strategy_keep_last_50 import apply_keep_last_50pct
from business_logic.compaction.strategy_summarize_all import apply_summarize_all
from business_logic.compaction.strategy_summarize_old60 import apply_summarize_old60_keep_new40
from database.models import CompactionEvent, Conversation

_VALID_STRATEGIES = {"summarize_all", "keep_last_50pct", "summarize_old60_keep_new40"}
_VALID_TRIGGER_TYPES = {"auto_hitl", "manual"}


class UnknownCompactionStrategyError(ValueError):
    pass


class UnknownTriggerTypeError(ValueError):
    pass


@dataclass(frozen=True)
class RunCompactionResult:
    compaction_event_id: str
    tokens_before: int
    tokens_after: int


def run_compaction(
    db: Session,
    chat_model: BaseChatModel,
    conversation: Conversation,
    strategy: str,
    trigger_type: str,
) -> RunCompactionResult:
    if strategy not in _VALID_STRATEGIES:
        raise UnknownCompactionStrategyError(f"Unknown compaction strategy: {strategy!r}")
    if trigger_type not in _VALID_TRIGGER_TYPES:
        raise UnknownTriggerTypeError(f"Unknown trigger_type: {trigger_type!r}")

    summary_message_id = None
    if strategy == "summarize_all":
        outcome = apply_summarize_all(db, chat_model, conversation)
        summary_message_id = outcome.summary_message.message_id
    elif strategy == "keep_last_50pct":
        outcome = apply_keep_last_50pct(db, conversation)
    else:
        outcome = apply_summarize_old60_keep_new40(db, chat_model, conversation)
        summary_message_id = outcome.summary_message.message_id

    event = CompactionEvent(
        compaction_id=str(uuid.uuid4()),
        conversation_id=conversation.conversation_id,
        strategy=strategy,
        trigger_type=trigger_type,
        messages_before_count=outcome.messages_before_count,
        tokens_before=outcome.tokens_before,
        tokens_after=outcome.tokens_after,
        summary_message_id=summary_message_id,
    )
    db.add(event)
    db.commit()
    db.refresh(event)

    return RunCompactionResult(
        compaction_event_id=event.compaction_id,
        tokens_before=outcome.tokens_before,
        tokens_after=outcome.tokens_after,
    )
