"""MCP servers and tools: what is connected, what it can do, and which tools
the user has switched on. Backs the sidebar's tools/servers panel (point 2)."""

import json

from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from business_logic.mcp.extract_screenshot import is_safe_filename
from business_logic.mcp.list_message_screenshots import list_message_screenshots
from business_logic.mcp.list_servers import (
    ToolNotFoundError,
    list_servers,
    set_tool_enabled,
)
from core.config import SCREENSHOTS_DIR
from core.auth_dependency import get_current_user
from core.jwt_verify import AccessTokenClaims
from database.session import get_db
from mcp_runtime import browser_session_pool
from schemas.mcp_schema import (
    BrowserSessionOut,
    McpServerOut,
    McpToolOut,
    SetToolEnabledRequest,
)

router = APIRouter(prefix="/mcp", tags=["mcp"])


@router.get("/servers", response_model=list[McpServerOut])
def get_servers(
    db: Session = Depends(get_db),
    _user: AccessTokenClaims = Depends(get_current_user),
):
    return list_servers(db)


@router.put("/tools/{tool_id}/enabled", response_model=McpToolOut)
def update_tool_enabled(
    tool_id: str,
    body: SetToolEnabledRequest,
    db: Session = Depends(get_db),
    _user: AccessTokenClaims = Depends(get_current_user),
):
    try:
        return set_tool_enabled(db, tool_id, body.is_enabled)
    except ToolNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"No tool {tool_id}"
        ) from None


@router.get("/messages/{message_id}/screenshots", response_model=list[str])
def get_message_screenshots(
    message_id: str,
    db: Session = Depends(get_db),
    _user: AccessTokenClaims = Depends(get_current_user),
):
    """Screenshot filenames captured while answering this message, in order.

    Lets a reloaded conversation show its screenshots again — they are not only
    available in the response of the request that produced them.
    """
    return list_message_screenshots(db, message_id)


@router.get("/screenshots/{filename}")
def get_screenshot(
    filename: str,
    _user: AccessTokenClaims = Depends(get_current_user),
):
    """Serve one screenshot image for display in the chat."""
    # The filename decides which file is read, so it is validated against the
    # exact shape the browser server produces before touching the filesystem.
    # Without this, "..%2F..%2Fsecret" would escape the screenshots directory.
    if not is_safe_filename(filename):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Invalid screenshot name")

    path = SCREENSHOTS_DIR / filename
    # resolve() then compare: a symlink inside the directory could still point
    # outside it, and the name check alone would not catch that.
    if not path.resolve().is_relative_to(SCREENSHOTS_DIR.resolve()) or not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="Screenshot not found")

    return FileResponse(path, media_type="image/png")


@router.get("/live-view")
def get_live_view(
    _user: AccessTokenClaims = Depends(get_current_user),
):
    """What the browser is looking at right now, while a task is still running.

    The final screenshot only reaches the UI with the tool's return value, which
    means nothing at all is visible during the minute a browser task can take.
    The browser server keeps one file current (mcp_server/live_view.py) and this
    hands it over, so the UI can poll instead of waiting in silence.

    204 when there is no frame yet — that is the normal state before a browser
    has opened anything, not an error, and the poller simply shows nothing.
    """
    status_path = SCREENSHOTS_DIR / "live.json"
    if not status_path.is_file():
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    try:
        state = json.loads(status_path.read_text())
    except (OSError, ValueError):
        # Mid-write or truncated. The next poll is two seconds away.
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return state


@router.get("/live-view/frame")
def get_live_view_frame(
    _user: AccessTokenClaims = Depends(get_current_user),
):
    """The live frame itself. Fixed name, so it is fetched separately from the
    status above and can be cache-busted by the timestamp that comes with it."""
    path = SCREENSHOTS_DIR / "live.png"
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="No live frame")
    # no-store, unlike the proof screenshots: that filename is unique per
    # capture and immutable, this one is overwritten in place, so a cached copy
    # would freeze the preview on its first frame.
    return FileResponse(path, media_type="image/png",
                        headers={"Cache-Control": "no-store"})


@router.get("/conversations/{conversation_id}/browser", response_model=BrowserSessionOut)
def get_browser_state(
    conversation_id: str,
    _user: AccessTokenClaims = Depends(get_current_user),
):
    """Whether this conversation currently has a browser open."""
    return BrowserSessionOut(
        conversation_id=conversation_id,
        is_open=browser_session_pool.has_client(conversation_id),
    )


@router.delete(
    "/conversations/{conversation_id}/browser",
    status_code=status.HTTP_204_NO_CONTENT,
)
def close_browser_session(
    conversation_id: str,
    _user: AccessTokenClaims = Depends(get_current_user),
):
    """Close this conversation's browser and free its Chromium process.

    Idempotent: closing a conversation that has no browser is not an error, so
    the UI can offer the control without first checking.
    """
    browser_session_pool.release(conversation_id)
