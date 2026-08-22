"""Turn MCP tool definitions into LangChain tools the model can call.

An MCP tool is a name, a description and a JSON Schema. A LangChain tool is a
callable with a pydantic argument model. This module converts one into the other
so the browser tools can be bound to any chat model, and so the descriptions
written in mcp_server/mcp_tools/browser_tools/ are what the model actually reads.

Only tools the user has left switched ON are built (mcp_tools.is_enabled), which
is what makes the sidebar's per-tool switches take effect.
"""

import json
import logging

from langchain_core.tools import StructuredTool
from pydantic import Field, create_model
from sqlalchemy import select
from sqlalchemy.orm import Session

from business_logic.mcp.execute_tool import execute_tool
from database.models import McpTool

log = logging.getLogger(__name__)

# JSON Schema scalar types -> Python types. The browser tools take only scalars,
# so anything outside this map falls back to str rather than guessing: passing a
# wrong-but-simple type is recoverable, inventing a nested model is not.
_JSON_TYPE_TO_PYTHON = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
}


def _args_model(tool_name: str, schema: dict):
    """Build a pydantic model from a JSON Schema `properties` block."""
    properties = (schema or {}).get("properties") or {}
    required = set((schema or {}).get("required") or [])

    fields = {}
    for arg_name, spec in properties.items():
        python_type = _JSON_TYPE_TO_PYTHON.get(spec.get("type"), str)
        description = spec.get("description", "")

        if arg_name in required:
            fields[arg_name] = (python_type, Field(..., description=description))
        else:
            # Preserve the server's own default so an omitted argument behaves
            # the same whether the model passes it or not.
            fields[arg_name] = (
                python_type,
                Field(spec.get("default"), description=description),
            )

    # create_model needs a valid identifier for the class name.
    class_name = "".join(part.capitalize() for part in tool_name.split("_")) + "Args"
    return create_model(class_name, **fields)


def build_langchain_tools(
    db: Session, conversation_id: str, message_id: str
) -> list[StructuredTool]:
    """Build callable tools bound to this conversation and message.

    conversation_id decides WHICH browser the call lands on; message_id is what
    the audit row is attached to. Both are fixed per turn, so they are closed
    over here rather than asked of the model — the model must not be able to
    choose whose browser it drives.
    """
    rows = db.scalars(
        select(McpTool).where(McpTool.is_enabled == True)  # noqa: E712 (SQL, not Python)
    ).all()

    tools: list[StructuredTool] = []
    for row in rows:
        try:
            schema = json.loads(row.input_schema or "{}")
        except json.JSONDecodeError:
            log.warning("tool %r has unreadable input_schema; skipping", row.name)
            continue

        tools.append(_build_one(db, conversation_id, message_id, row.name,
                                row.description or "", schema))

    return tools


def _build_one(
    db: Session,
    conversation_id: str,
    message_id: str,
    tool_name: str,
    description: str,
    schema: dict,
) -> StructuredTool:
    def _call(**kwargs) -> str:
        return execute_tool(db, conversation_id, message_id, tool_name, kwargs)

    return StructuredTool.from_function(
        func=_call,
        name=tool_name,
        description=description,
        args_schema=_args_model(tool_name, schema),
    )
