"""
Client for the browser-automation MCP server.

Spawns mcp_server/server.py as a subprocess and talks MCP over its stdin/stdout.

The connection is deliberately LONG-LIVED. The server holds one real browser, so
disconnecting between tool calls would throw away the browser — and with it any
login the agent had completed. Connect once when a task starts, keep it for the
whole task, disconnect when it ends.
"""

from typing import Any

from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport
from mcp.types import Tool

from .config import (
    MCP_PYTHON,
    MCP_SERVER_DIR,
    MCP_SERVER_SCRIPT,
    TOOL_TIMEOUT_SECONDS,
    browser_server_env,
)


class BrowserMCPClient:
    """A single session with the browser MCP server."""

    def __init__(self):
        transport = PythonStdioTransport(
            script_path=str(MCP_SERVER_SCRIPT),
            python_cmd=MCP_PYTHON,
            # cwd matters: server.py adds its own directory to sys.path, and the
            # screenshots directory is resolved relative to the server package.
            cwd=str(MCP_SERVER_DIR),
            # Without this the subprocess gets only the SDK's fixed safe list of
            # variables and cannot find Chromium in a container. See
            # config.browser_server_env for what it forwards and why.
            env=browser_server_env(),
        )
        self._client = Client(transport, timeout=TOOL_TIMEOUT_SECONDS)

    # ---- lifecycle ----
    async def connect(self) -> None:
        """Spawn the server subprocess and open the MCP session."""
        await self._client.__aenter__()

    async def disconnect(self) -> None:
        """Close the session and terminate the server (and its browser)."""
        await self._client.close()

    def is_connected(self) -> bool:
        return self._client.is_connected()

    async def __aenter__(self) -> "BrowserMCPClient":
        await self.connect()
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.disconnect()

    # ---- discovery ----
    async def list_tools(self) -> list[Tool]:
        """Every tool the server exposes, with its description and input schema.

        This is what populates the `mcp_tools` table and the tool switches in the
        UI — the tool list is read from the server, never hardcoded.
        """
        return await self._client.list_tools()

    # ---- invocation ----
    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None):
        """Invoke a tool by name.

        raise_on_error=False so a failing tool returns a result carrying the error
        instead of raising. A browser action failing (element gone, page changed)
        is normal and something the agent should read and react to, not an
        exception that tears down the whole turn.
        """
        return await self._client.call_tool(
            name, arguments or {}, raise_on_error=False)
