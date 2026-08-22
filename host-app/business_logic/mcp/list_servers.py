"""Read the MCP catalog for the UI, and flip individual tool switches."""

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from database.models import McpServer, McpTool


class ToolNotFoundError(Exception):
    """Raised when a tool id does not exist."""


def list_servers(db: Session) -> list[McpServer]:
    """Every server with its tools, for the sidebar panel.

    selectinload avoids the N+1 query a lazy relationship would cause when the
    response serialiser walks each server's tools.
    """
    return list(
        db.scalars(
            select(McpServer)
            .options(selectinload(McpServer.tools))
            .order_by(McpServer.name)
        )
    )


def set_tool_enabled(db: Session, tool_id: str, is_enabled: bool) -> McpTool:
    """Turn one tool on or off.

    Takes effect on the NEXT message: tools are bound to the model at the start
    of a turn, so a switch flipped mid-turn cannot retract a call already made.
    """
    tool = db.get(McpTool, tool_id)
    if tool is None:
        raise ToolNotFoundError(tool_id)

    tool.is_enabled = is_enabled
    db.commit()
    db.refresh(tool)
    return tool
