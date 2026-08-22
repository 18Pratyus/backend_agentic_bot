"""Invoke one MCP tool and record what happened in mcp_tool_calls.

Every tool call the agent makes goes through here, so this is the single place
that knows how to talk to a browser server AND the single place that writes the
audit trail. Keeping those together is deliberate: a call that ran but was not
logged is worse than one that never ran, because nothing downstream can tell.
"""

import json
import logging
import time
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from business_logic.mcp.redact_tool_io import redact_arguments, summarize_result
from database.models import McpTool, McpToolCall
from mcp_runtime import browser_session_pool
from mcp_runtime.mcp_loop import run_coroutine

log = logging.getLogger(__name__)

# A full-page perception pass runs YOLO plus OCR over every viewport, and the
# very first call in a process also loads those models. This ceiling is generous
# on purpose — timing out mid-task strands the browser in a half-finished state.
TOOL_TIMEOUT_S = 300.0

# Screenshots come back as image content, which must not be stored inline: a PNG
# is hundreds of KB and would bloat every query that reads this table.
_IMAGE_PLACEHOLDER = "[image returned — saved under mcp_server/screenshots/]"


def execute_tool(
    db: Session,
    conversation_id: str,
    message_id: str,
    tool_name: str,
    arguments: dict,
) -> str:
    """Run a tool and return its reply as text for the agent to read.

    Failures are returned as text rather than raised. A browser action failing —
    an element gone, a page changed underneath — is an ordinary event the agent
    should read and react to, not an exception that abandons the whole turn.
    """
    client = browser_session_pool.get_client(conversation_id)

    started = time.monotonic()
    status = "success"
    result_text: str | None = None
    error_text: str | None = None

    try:
        result = run_coroutine(
            client.call_tool(tool_name, arguments), timeout=TOOL_TIMEOUT_S
        )
        result_text = _extract_text(result)
        if getattr(result, "is_error", False):
            status = "error"
    except TimeoutError:
        status = "timeout"
        error_text = f"{tool_name} did not finish within {TOOL_TIMEOUT_S:.0f}s."
        log.warning("tool %s timed out", tool_name)
    except Exception as exc:
        status = "error"
        error_text = f"{tool_name} failed: {exc}"
        log.warning("tool %s failed: %s", tool_name, exc)

    duration_ms = int((time.monotonic() - started) * 1000)
    reply = result_text if error_text is None else error_text

    _record_call(
        db,
        message_id=message_id,
        tool_name=tool_name,
        arguments=arguments,
        result_text=result_text,
        reply=reply,
        status=status,
        duration_ms=duration_ms,
    )
    return reply or ""


def _extract_text(result) -> str:
    """Flatten an MCP result's content blocks into text the agent can read."""
    blocks = getattr(result, "content", None) or []
    parts: list[str] = []
    for block in blocks:
        text = getattr(block, "text", None)
        # An image block carries base64 data, not text. Naming it is useful; the
        # bytes are not — the file itself is already on disk beside the server.
        parts.append(text if text is not None else _IMAGE_PLACEHOLDER)
    return "\n".join(parts)


def _record_call(
    db: Session,
    *,
    message_id: str,
    tool_name: str,
    arguments: dict,
    result_text: str | None,
    reply: str | None,
    status: str,
    duration_ms: int,
) -> None:
    """Write the audit row. Never raises — see the comment inside."""
    try:
        tool_row = db.scalar(select(McpTool).where(McpTool.name == tool_name))
        safe_args = redact_arguments(tool_name, arguments, result_text)

        db.add(
            McpToolCall(
                tool_call_id=str(uuid.uuid4()),
                message_id=message_id,
                tool_id=tool_row.tool_id if tool_row else None,
                input_params=json.dumps(safe_args),
                output_result=summarize_result(reply),
                status=status,
                duration_ms=duration_ms,
            )
        )
        db.commit()
    except Exception as exc:
        # The tool has ALREADY run and its effect is on a real web page. Failing
        # the turn now because bookkeeping failed would hide a completed action
        # from the user, which is worse than an incomplete audit trail.
        log.error("could not record tool call for %s: %s", tool_name, exc)
        db.rollback()
