"""Deleting a conversation and everything hanging off it."""

from sqlalchemy.orm import Session

from business_logic.conversation.get_conversation import get_owned_conversation_or_404


def delete_conversation(db: Session, conversation_id: str, user_id: str) -> None:
    """Delete one conversation, or raise if it is missing or not this user's.

    Messages, tool calls, and compaction events go with it: every one of those
    tables declares ON DELETE CASCADE on its conversation/message foreign key
    (database/schema_sql.py), and database/engine.py turns on the SQLite pragma
    that makes those cascades actually fire. So this is one DELETE, not a
    hand-written sweep that would drift as tables are added.

    What is deliberately NOT touched is the LangGraph checkpoint for this
    thread: it lives in a separate database file, and every turn already clears
    it before rebuilding from the DB chain (see run_agent_turn), so a leftover
    row is inert. Removing it would mean reaching across a storage boundary for
    no behavioural gain.
    """
    conversation = get_owned_conversation_or_404(db, conversation_id, user_id)
    db.delete(conversation)
    db.commit()
