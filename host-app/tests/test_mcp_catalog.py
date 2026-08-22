"""Tool-catalog sync (point 2): mirroring a server's list_tools into the DB,
and the per-tool on/off switches that read from it."""

from dataclasses import dataclass, field

import pytest

from business_logic.mcp.list_servers import (
    ToolNotFoundError,
    list_servers,
    set_tool_enabled,
)
from business_logic.mcp.sync_tool_catalog import mark_disconnected, sync_catalog
from database.models import McpServer, McpTool


@dataclass
class FakeTool:
    """Stands in for an MCP Tool object (name/description/inputSchema)."""

    name: str
    description: str = ""
    inputSchema: dict = field(default_factory=dict)  # noqa: N815 (MCP wire name)


def _sync(db, tools):
    return sync_catalog(db, "browser-automation", "Browser Automation", "stdio", tools)


def test_sync_creates_server_and_tools(db_session):
    _sync(db_session, [FakeTool("open_url", "Open a page"), FakeTool("click_element")])

    server = db_session.get(McpServer, "browser-automation")
    assert server is not None
    assert server.status == "connected"
    assert server.last_connected_at is not None
    assert {t.name for t in server.tools} == {"open_url", "click_element"}


def test_new_tools_arrive_enabled(db_session):
    _sync(db_session, [FakeTool("open_url")])
    tool = db_session.query(McpTool).filter_by(name="open_url").one()
    assert tool.is_enabled is True


def test_resync_preserves_user_disabled_switch(db_session):
    """The whole point of upserting rather than delete-and-recreate: a tool the
    user switched OFF must stay off across a restart."""
    _sync(db_session, [FakeTool("open_url", "old text")])
    tool = db_session.query(McpTool).filter_by(name="open_url").one()
    set_tool_enabled(db_session, tool.tool_id, False)

    _sync(db_session, [FakeTool("open_url", "new text")])

    tool = db_session.query(McpTool).filter_by(name="open_url").one()
    assert tool.is_enabled is False, "user's off-switch was reset by a re-sync"
    assert tool.description == "new text", "description should still refresh"


def test_resync_keeps_tool_id_stable(db_session):
    """The UI holds tool_ids; regenerating them would break its switches."""
    _sync(db_session, [FakeTool("open_url")])
    first = db_session.query(McpTool).filter_by(name="open_url").one().tool_id

    _sync(db_session, [FakeTool("open_url")])
    second = db_session.query(McpTool).filter_by(name="open_url").one().tool_id
    assert first == second


def test_removed_tool_is_dropped(db_session):
    _sync(db_session, [FakeTool("open_url"), FakeTool("retired_tool")])
    _sync(db_session, [FakeTool("open_url")])

    names = {t.name for t in db_session.query(McpTool).all()}
    assert names == {"open_url"}


def test_input_schema_round_trips(db_session):
    schema = {
        "type": "object",
        "properties": {"url": {"type": "string", "description": "Address"}},
        "required": ["url"],
    }
    _sync(db_session, [FakeTool("open_url", "Open", schema)])

    tool = db_session.query(McpTool).filter_by(name="open_url").one()
    import json

    assert json.loads(tool.input_schema) == schema


def test_list_servers_includes_tools(db_session):
    _sync(db_session, [FakeTool("open_url"), FakeTool("observe_page")])
    servers = list_servers(db_session)
    assert len(servers) == 1
    assert len(servers[0].tools) == 2


def test_set_tool_enabled_unknown_id_raises(db_session):
    with pytest.raises(ToolNotFoundError):
        set_tool_enabled(db_session, "no-such-tool", True)


def test_mark_disconnected(db_session):
    _sync(db_session, [FakeTool("open_url")])
    mark_disconnected(db_session, "browser-automation")
    assert db_session.get(McpServer, "browser-automation").status == "disconnected"


def test_mark_disconnected_unknown_server_is_noop(db_session):
    mark_disconnected(db_session, "never-existed")  # must not raise
