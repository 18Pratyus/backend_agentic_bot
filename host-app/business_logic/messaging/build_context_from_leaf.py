"""Walks parent_message_id from a leaf up toward the root — this is the
exact context sent to the LLM, and (via get_message_chain) the exact active
window compaction strategies operate on.

stop_at_message_id is conversation.context_start_message_id (point 7,
compaction): once compaction has run, the walk stops there instead of at the
true root, so summarized-away history stays in the DB (still scrollable) but
is excluded from what gets sent to the model.
"""

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy.orm import Session

from database.models import Conversation, Message


def get_message_chain(
    db: Session, leaf_message_id: str | None, stop_at_message_id: str | None = None
) -> list[Message]:
    """Oldest-first list of Message rows from stop_at_message_id (or the true
    root) down to leaf_message_id, inclusive of both ends."""
    if leaf_message_id is None:
        return []

    chain: list[Message] = []
    current_id: str | None = leaf_message_id
    while current_id is not None:
        message = db.get(Message, current_id)
        if message is None:
            break
        chain.append(message)
        if current_id == stop_at_message_id:
            break
        current_id = message.parent_message_id

    chain.reverse()
    return chain


def to_langchain_message(message: Message) -> BaseMessage:
    """Public: business_logic/compaction reuses this to convert a segment of
    the chain (not the whole thing) before summarizing it.

    id=message.message_id matters beyond bookkeeping: the LangGraph
    checkpointer keeps per-thread_id state across calls via the add_messages
    reducer, which merges by id — same id updates in place, no id appends.
    Without a stable id here, every turn rebuilds fresh messages with random
    ids, so the reducer just appends the whole rebuilt history on top of what
    it already had, duplicating everything from the second message onward.
    """
    if message.role == "human":
        return HumanMessage(content=message.content, id=message.message_id)
    return AIMessage(content=message.content, id=message.message_id)


def build_context_from_leaf(
    db: Session, leaf_message_id: str | None, stop_at_message_id: str | None = None
) -> list[BaseMessage]:
    chain = get_message_chain(db, leaf_message_id, stop_at_message_id)
    return [to_langchain_message(message) for message in chain]


def recompute_context_token_count(db: Session, conversation: Conversation) -> int:
    """Sums token_count over the current active window (context_start_message_id
    to active_leaf_message_id) — recomputed rather than incrementally tracked,
    so edits/pruning/compaction can't let it drift out of sync with reality.
    Drives the circular context-usage % in the UI (point 7)."""
    chain = get_message_chain(db, conversation.active_leaf_message_id, conversation.context_start_message_id)
    total = sum(message.token_count or 0 for message in chain)
    conversation.context_token_count = total
    return total
