"""The one Self-RAG MCP client this process uses.

Contrast with browser_session_pool, which keeps a client PER CONVERSATION: a
browser is a stateful session, and two conversations sharing one would fight
over the same window and the same logins.

RAG needs none of that. The server holds nothing durable between calls, and
every tool takes the namespace it should act on as an argument — so one shared
connection serves every user safely, and the subprocess (plus its import of the
Pinecone and Gemini SDKs) is paid for once per process rather than once per user.

The connection is created lazily on first use, so a deployment that never
touches RAG never spawns the server at all.
"""

import logging
import threading

from mcp_client.rag_mcp_client import RagMCPClient
from mcp_runtime.mcp_loop import run_coroutine

log = logging.getLogger(__name__)

_client: RagMCPClient | None = None
# Two ingestion jobs can start at the same moment; without this they would each
# spawn a server and one would be leaked with no reference left to close it.
_lock = threading.Lock()


def get_client() -> RagMCPClient:
    """The shared client, connecting on first use."""
    global _client
    if _client is not None and _client.is_connected():
        return _client

    with _lock:
        if _client is not None and _client.is_connected():
            return _client

        client = RagMCPClient()
        # Connect on the shared MCP loop, not a fresh one: an stdio client binds
        # its subprocess pipes to the loop that opened them, so a loop that is
        # torn down takes the server with it. See mcp_runtime/mcp_loop.py.
        run_coroutine(client.connect())
        _client = client
        log.info("Self-RAG MCP client connected")
        return _client


def close() -> None:
    """Disconnect and terminate the server. Called on application shutdown."""
    global _client
    with _lock:
        if _client is None:
            return
        try:
            run_coroutine(_client.disconnect(), timeout=10)
        except Exception as exc:
            log.warning("could not close Self-RAG client cleanly: %s", exc)
        _client = None
        log.info("Self-RAG MCP client closed")
