"""Which screenshots were taken while answering a given message.

Read back out of mcp_tool_calls rather than stored on the message itself. The
audit row already records the tool's reply, and that reply names the file — so
the history is already there and needs no extra column and no migration.

This is what lets a reloaded conversation still show its screenshots, instead of
them only appearing in the response of the request that produced them.
"""

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from business_logic.mcp.extract_screenshot import extract_screenshots
from database.models import McpToolCall


def list_message_screenshots(db: Session, message_id: str) -> list[str]:
    """Screenshot filenames captured for one message, oldest first."""
    rows = db.scalars(
        select(McpToolCall)
        .where(McpToolCall.message_id == message_id)
        # Ordered by rowid — SQLite's insertion order — NOT by created_at.
        # created_at comes from datetime('now'), which is only accurate to the
        # second, and an agent easily takes two screenshots within one second.
        # Those rows tie, and any tiebreaker on tool_call_id sorts by a random
        # UUID, so the pictures reach the user in the wrong order.
        .order_by(text("rowid"))
    )

    filenames: list[str] = []
    for row in rows:
        for name in extract_screenshots(row.output_result):
            # A tool can be called more than once and the same file must not be
            # rendered twice, but order is meaningful — keep the first sighting.
            if name not in filenames:
                filenames.append(name)
    return filenames


def attach_screenshots(db: Session, messages: list) -> None:
    """Attach each assistant message's screenshots, for rendering a loaded chat.

    Tool calls are logged against the message that TRIGGERED them — the human
    one, because the assistant message does not exist while the tools are still
    running. The user reads the proof as part of the answer though, so each
    assistant message borrows the screenshots recorded against its parent.
    """
    for message in messages:
        if message.role != "assistant" or not message.parent_message_id:
            continue
        shots = list_message_screenshots(db, message.parent_message_id)
        if shots:
            # Set on the ORM object so Pydantic's from_attributes picks it up
            # when the route serialises it.
            message.screenshots = shots
