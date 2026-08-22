"""Building LangChain tools from the stored catalog, and the Agent Mode gate.

The gate matters more than it looks: with Agent Mode off the model is never
shown the tools at all, so there is nothing for it to call. That is a stronger
guarantee than refusing calls after the fact.
"""

import json

from business_logic.mcp.build_langchain_tools import build_langchain_tools
from business_logic.mcp.list_servers import set_tool_enabled
from business_logic.mcp.sync_tool_catalog import sync_catalog
from database.models import McpTool

OPEN_URL_SCHEMA = {
    "type": "object",
    "properties": {"url": {"type": "string", "description": "Address to open"}},
    "required": ["url"],
}
SCROLL_SCHEMA = {
    "type": "object",
    "properties": {
        "direction": {"type": "string", "description": "down/up/top", "default": "down"},
        "amount": {"type": "integer", "description": "screens", "default": 1},
    },
}
CHECKBOX_SCHEMA = {
    "type": "object",
    "properties": {
        "element_id": {"type": "integer", "description": "id"},
        "checked": {"type": "boolean", "description": "state", "default": True},
    },
    "required": ["element_id"],
}


class FakeTool:
    def __init__(self, name, description="", schema=None):
        self.name = name
        self.description = description
        self.inputSchema = schema or {}


def _seed(db, tools):
    sync_catalog(db, "browser-automation", "Browser Automation", "stdio", tools)


def test_builds_a_tool_per_enabled_row(db_session):
    _seed(db_session, [
        FakeTool("open_url", "Open a page", OPEN_URL_SCHEMA),
        FakeTool("scroll_page", "Scroll", SCROLL_SCHEMA),
    ])
    tools = build_langchain_tools(db_session, "conv-1", "msg-1")
    assert {t.name for t in tools} == {"open_url", "scroll_page"}


def test_description_reaches_the_model(db_session):
    """The model picks tools by description, so it must survive the round trip."""
    _seed(db_session, [FakeTool("open_url", "Open a page and wait", OPEN_URL_SCHEMA)])
    tool = build_langchain_tools(db_session, "conv-1", "msg-1")[0]
    assert tool.description == "Open a page and wait"


def test_disabled_tool_is_not_built(db_session):
    _seed(db_session, [
        FakeTool("open_url", "Open", OPEN_URL_SCHEMA),
        FakeTool("scroll_page", "Scroll", SCROLL_SCHEMA),
    ])
    row = db_session.query(McpTool).filter_by(name="scroll_page").one()
    set_tool_enabled(db_session, row.tool_id, False)

    tools = build_langchain_tools(db_session, "conv-1", "msg-1")
    assert {t.name for t in tools} == {"open_url"}


def test_required_and_optional_arguments(db_session):
    _seed(db_session, [FakeTool("scroll_page", "Scroll", SCROLL_SCHEMA)])
    tool = build_langchain_tools(db_session, "conv-1", "msg-1")[0]
    schema = tool.args_schema.model_json_schema()

    assert set(schema["properties"]) == {"direction", "amount"}
    # Both have defaults in the MCP schema, so neither should be required.
    assert not schema.get("required")


def test_argument_types_are_preserved(db_session):
    """An integer element_id arriving as a string would fail inside the server."""
    _seed(db_session, [FakeTool("set_checkbox", "Tick", CHECKBOX_SCHEMA)])
    tool = build_langchain_tools(db_session, "conv-1", "msg-1")[0]
    props = tool.args_schema.model_json_schema()["properties"]

    assert props["element_id"]["type"] == "integer"
    assert props["checked"]["type"] == "boolean"


def test_required_argument_is_marked_required(db_session):
    _seed(db_session, [FakeTool("open_url", "Open", OPEN_URL_SCHEMA)])
    tool = build_langchain_tools(db_session, "conv-1", "msg-1")[0]
    assert "url" in tool.args_schema.model_json_schema()["required"]


def test_unreadable_schema_is_skipped_not_fatal(db_session):
    """One malformed row must not take every other tool down with it."""
    _seed(db_session, [FakeTool("open_url", "Open", OPEN_URL_SCHEMA)])
    broken = McpTool(
        tool_id="broken-1",
        server_id="browser-automation",
        name="broken_tool",
        description="",
        input_schema="{not json",
        is_enabled=True,
    )
    db_session.add(broken)
    db_session.commit()

    tools = build_langchain_tools(db_session, "conv-1", "msg-1")
    assert {t.name for t in tools} == {"open_url"}


def test_empty_catalog_builds_nothing(db_session):
    assert build_langchain_tools(db_session, "conv-1", "msg-1") == []


def test_schema_json_is_valid_for_every_tool(db_session):
    """Guards the JSON-Schema -> pydantic conversion against silent breakage."""
    _seed(db_session, [
        FakeTool("open_url", "Open", OPEN_URL_SCHEMA),
        FakeTool("scroll_page", "Scroll", SCROLL_SCHEMA),
        FakeTool("set_checkbox", "Tick", CHECKBOX_SCHEMA),
    ])
    for tool in build_langchain_tools(db_session, "conv-1", "msg-1"):
        assert json.dumps(tool.args_schema.model_json_schema())
