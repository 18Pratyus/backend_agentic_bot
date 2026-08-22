"""
Keeps one browser MCP connection alive per conversation.

Keyed by conversation_id, not per-process and not per-request:

  per request  would close the browser between "type the password" and "click
               Sign in" — the two arrive as separate turns, and the login would
               be lost in between.
  per process  would let two chats share one browser, so a site logged into in
               one conversation would appear logged-in in another user's chat.

One connection therefore means one Chromium per active conversation, which is
genuinely heavy. release() exists so a conversation can give its browser back
when a task finishes, and close_all() runs on application shutdown so no
orphaned browser survives the server.
"""

import logging
import threading

from mcp_client.browser_mcp_client import BrowserMCPClient

from mcp_runtime.mcp_loop import run_coroutine

log = logging.getLogger(__name__)

# Connecting spawns a Python subprocess which imports torch and Playwright, so
# the first connect for a conversation is slow. Everything after is fast.
_CONNECT_TIMEOUT_S = 180.0
_CLOSE_TIMEOUT_S = 30.0

_clients: dict[str, BrowserMCPClient] = {}
_lock = threading.Lock()


def get_client(conversation_id: str) -> BrowserMCPClient:
    """Return this conversation's browser client, connecting on first use.

    The lock is held across the connect, not just the dict lookup: two messages
    sent in quick succession must not each spawn a browser for the same chat and
    leave one of them orphaned with no reference to close it.
    """
    with _lock:
        client = _clients.get(conversation_id)
        if client is not None and client.is_connected():
            return client

        # A client that exists but is no longer connected means the subprocess
        # died (crash, or the agent called close_browser). Drop it and rebuild.
        if client is not None:
            log.info("browser for conversation %s was disconnected; reconnecting",
                     conversation_id)
            _clients.pop(conversation_id, None)

        log.info("connecting browser MCP server for conversation %s", conversation_id)
        client = BrowserMCPClient()
        run_coroutine(client.connect(), timeout=_CONNECT_TIMEOUT_S)
        _clients[conversation_id] = client
        return client


def has_client(conversation_id: str) -> bool:
    """True if this conversation already has a browser open."""
    with _lock:
        client = _clients.get(conversation_id)
        return client is not None and client.is_connected()


def release(conversation_id: str) -> None:
    """Close this conversation's browser, if it has one."""
    with _lock:
        client = _clients.pop(conversation_id, None)
    if client is None:
        return
    _disconnect_quietly(client, conversation_id)


def close_all() -> None:
    """Close every open browser. Called on application shutdown."""
    with _lock:
        items = list(_clients.items())
        _clients.clear()
    for conversation_id, client in items:
        _disconnect_quietly(client, conversation_id)


def _disconnect_quietly(client: BrowserMCPClient, conversation_id: str) -> None:
    """Disconnect without letting a failure stop the caller.

    Shutdown and cleanup paths must not raise: a browser that already died takes
    its pipes with it, and complaining about that would mask the real reason the
    application was shutting down.
    """
    try:
        run_coroutine(client.disconnect(), timeout=_CLOSE_TIMEOUT_S)
        log.info("closed browser for conversation %s", conversation_id)
    except Exception as exc:
        log.warning("could not cleanly close browser for conversation %s: %s",
                    conversation_id, exc)
