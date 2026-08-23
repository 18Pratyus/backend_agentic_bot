"""Deleting a conversation and everything hanging off it."""

from sqlalchemy import update
from sqlalchemy.orm import Session

from business_logic.conversation.get_conversation import get_owned_conversation_or_404
from database.models import CompactionEvent, RagJob, UserPreference


def delete_conversation(db: Session, conversation_id: str, user_id: str) -> None:
    """Delete one conversation, or raise if it is missing or not this user's.

    Messages and tool calls go with it for free: both declare ON DELETE CASCADE
    on their conversation/message foreign key (database/schema_sql.py), and
    database/engine.py turns on the SQLite pragma that makes those cascades
    actually fire.

    Three tables reference this conversation WITHOUT a cascade, and each needs
    a different answer:

    compaction_events belongs to the conversation and is meaningless without
    it, so it is deleted. It cannot be left to the database, because its
    summary_message_id column has no cascade either: the ORM deletes messages
    before the conversation row, and a live compaction_events row pointing at
    one of those messages makes SQLite reject the message DELETE outright
    ("FOREIGN KEY constraint failed"). Clearing these first removes that
    blocker.

    user_preferences and rag_jobs do NOT belong to the conversation. A learned
    preference and a knowledge base are the USER's — a rag_agent is keyed on
    user_id, and the knowledge-base tool looks a user up by user_id alone
    (business_logic/rag/build_rag_tool.py), never by conversation. Their
    conversation columns are nullable breadcrumbs recording where something
    started, nothing more. So they are set to NULL: the row survives, only the
    origin is forgotten. Deleting them, or adding ON DELETE CASCADE, would
    destroy a user's knowledge base because they happened to tidy up the chat
    they first uploaded from.

    What is deliberately NOT touched is the LangGraph checkpoint for this
    thread: it lives in a separate database file, and every turn already clears
    it before rebuilding from the DB chain (see run_agent_turn), so a leftover
    row is inert. Removing it would mean reaching across a storage boundary for
    no behavioural gain.
    """
    conversation = get_owned_conversation_or_404(db, conversation_id, user_id)

    db.query(CompactionEvent).filter(
        CompactionEvent.conversation_id == conversation_id
    ).delete(synchronize_session=False)

    db.execute(
        update(UserPreference)
        .where(UserPreference.source_conversation_id == conversation_id)
        .values(source_conversation_id=None)
    )
    db.execute(
        update(RagJob)
        .where(RagJob.conversation_id == conversation_id)
        .values(conversation_id=None)
    )

    db.delete(conversation)
    db.commit()
