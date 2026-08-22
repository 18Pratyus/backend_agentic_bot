"""Hard-deletes every descendant of a message — not the message itself.

Per docs/PRODUCT_FLOWS_AND_SCHEMA.md flagged decision #4: hard delete, no
soft-delete/undo. Only direct children need an explicit DELETE here —
messages.parent_message_id has ON DELETE CASCADE in the schema, and every
connection runs with PRAGMA foreign_keys=ON (database/engine.py), so SQLite
itself cascades through grandchildren, great-grandchildren, etc.
"""

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from database.models import Message


def prune_children(db: Session, message_id: str) -> int:
    direct_child_ids = (
        db.execute(select(Message.message_id).where(Message.parent_message_id == message_id))
        .scalars()
        .all()
    )
    if not direct_child_ids:
        return 0

    db.execute(delete(Message).where(Message.parent_message_id == message_id))
    db.commit()
    return len(direct_child_ids)
