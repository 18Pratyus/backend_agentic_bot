"""Refresh the browser server's tool catalog in the database.

Run once at application startup so mcp_servers/mcp_tools reflect what the server
actually exposes today, and the UI's tool switches are built from reality rather
than from a list someone remembered to update.

This is cheap despite talking to the browser server: connecting only spawns the
Python subprocess, and that process creates its Chromium lazily on the first
actual tool call. Listing tools therefore costs an import, not a browser window.
"""

import logging

from mcp_client.browser_mcp_client import BrowserMCPClient
from mcp_client.config import TRANSPORT
from sqlalchemy.orm import Session

from business_logic.mcp.sync_tool_catalog import (
    BROWSER_SERVER_ID,
    BROWSER_SERVER_NAME,
    mark_disconnected,
    sync_catalog,
)
from mcp_runtime.mcp_loop import run_coroutine

log = logging.getLogger(__name__)

_STARTUP_TIMEOUT_S = 120.0


def refresh_browser_catalog(db: Session) -> int:
    """Sync the browser server's tools into the DB. Returns how many were found.

    A failure here is logged and swallowed, never raised: the browser server
    being unavailable must not stop the whole application from starting. The
    server row is marked disconnected so the UI can show that honestly, and
    plain chat carries on working.
    """
    client = BrowserMCPClient()
    try:
        run_coroutine(client.connect(), timeout=_STARTUP_TIMEOUT_S)
        tools = run_coroutine(client.list_tools(), timeout=_STARTUP_TIMEOUT_S)
        synced = sync_catalog(
            db,
            server_id=BROWSER_SERVER_ID,
            name=BROWSER_SERVER_NAME,
            transport=TRANSPORT,
            tools=tools,
        )
        log.info("browser catalog: %d tools available", len(synced))
        return len(synced)
    except Exception as exc:
        log.warning("could not refresh browser tool catalog: %s", exc)
        try:
            mark_disconnected(db, BROWSER_SERVER_ID)
        except Exception:
            log.exception("could not mark browser server disconnected")
        return 0
    finally:
        # This connection existed only to read the catalog. Real tool calls get
        # their own per-conversation connection from browser_session_pool, so
        # holding this one open would leave an idle subprocess for the life of
        # the application.
        try:
            run_coroutine(client.disconnect(), timeout=30.0)
        except Exception as exc:
            log.debug("catalog client disconnect: %s", exc)
