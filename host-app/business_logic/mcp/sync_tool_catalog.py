"""Discover what a server can do and mirror it into mcp_servers / mcp_tools.

This is what makes the sidebar's tool list real rather than hardcoded (point 2):
the server is asked what tools it has, and the DB is updated to match. Adding a
new tool to mcp_server/mcp_tools/browser_tools/ therefore makes it appear in the
UI with no change here and no migration.
"""

import json
import logging
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import McpServer, McpTool
from database.timestamps import now_sqlite_format

log = logging.getLogger(__name__)

# Stable id for the browser server. Fixed rather than random so re-syncing
# updates the same row instead of accumulating a new server every restart.
BROWSER_SERVER_ID = "browser-automation"
BROWSER_SERVER_NAME = "Browser Automation"
BROWSER_TRANSPORT = "stdio"


def upsert_server(
    db: Session,
    *,
    server_id: str = BROWSER_SERVER_ID,
    name: str = BROWSER_SERVER_NAME,
    transport: str = BROWSER_TRANSPORT,
    status: str = "connected",
) -> McpServer:
    """Create or refresh the server row."""
    server = db.get(McpServer, server_id)
    if server is None:
        server = McpServer(server_id=server_id, name=name, transport=transport)
        db.add(server)

    server.name = name
    server.transport = transport
    server.status = status
    if status == "connected":
        server.last_connected_at = now_sqlite_format()

    db.flush()
    return server


def sync_tools(db: Session, server_id: str, tools) -> list[McpTool]:
    """Mirror a server's list_tools response into mcp_tools.

    `tools` is what the MCP client returned — objects carrying name, description
    and inputSchema.

    Existing rows are updated in place rather than deleted and recreated, because
    is_enabled belongs to the user: wiping the table on every sync would silently
    switch every tool the user had turned off back on again.
    """
    existing = {
        tool.name: tool
        for tool in db.scalars(select(McpTool).where(McpTool.server_id == server_id))
    }
    seen: set[str] = set()
    synced: list[McpTool] = []

    for tool in tools:
        name = tool.name
        seen.add(name)
        schema = json.dumps(getattr(tool, "inputSchema", None) or {})
        description = (getattr(tool, "description", "") or "").strip()

        row = existing.get(name)
        if row is None:
            row = McpTool(
                tool_id=str(uuid.uuid4()),
                server_id=server_id,
                name=name,
                description=description,
                input_schema=schema,
                is_enabled=True,     # new tools arrive switched on
            )
            db.add(row)
        else:
            row.description = description
            row.input_schema = schema
            # is_enabled deliberately untouched — see docstring.

        synced.append(row)

    # A tool the server no longer exposes is removed, so the UI cannot offer a
    # switch for something that would fail if called.
    for name, row in existing.items():
        if name not in seen:
            log.info("tool %r no longer exposed by %s; removing", name, server_id)
            db.delete(row)

    db.flush()
    return synced


def sync_catalog(db: Session, server_id: str, name: str, transport: str, tools) -> list[McpTool]:
    """Upsert the server row and mirror its tools, committing once."""
    upsert_server(db, server_id=server_id, name=name, transport=transport, status="connected")
    synced = sync_tools(db, server_id, tools)
    db.commit()
    log.info("synced %d tools for server %s", len(synced), server_id)
    return synced


def mark_disconnected(db: Session, server_id: str = BROWSER_SERVER_ID) -> None:
    """Flag a server as disconnected so the UI can show it greyed out."""
    server = db.get(McpServer, server_id)
    if server is None:
        return
    server.status = "disconnected"
    db.commit()
