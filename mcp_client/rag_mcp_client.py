"""
Client for the Self-RAG MCP server.

Spawns rag_server/server.py as a subprocess and talks MCP over its stdin/stdout.

Kept separate from BrowserMCPClient rather than sharing a base class, because
the two have genuinely different lifetimes and that difference is the whole
point of having two servers:

  browser   The connection IS the session. Disconnecting throws away the
            browser and any login inside it, so one client is held per
            conversation for as long as the task runs.

  RAG       Nothing is held between calls except in-flight scratch (job_state).
            Everything durable is already in Pinecone or SQLite when a tool
            returns, so ONE client shared by the whole process is correct, and
            a dropped connection costs a reconnect and nothing else.

Folding these into a common base would mean writing an abstraction over the one
property that most needs to stay visible.
"""

from typing import Any

from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport
from mcp.types import Tool

from .config import (
    MCP_PYTHON,
    RAG_SERVER_DIR,
    RAG_SERVER_SCRIPT,
    RAG_TOOL_TIMEOUT_SECONDS,
    rag_server_env,
)


class RagMCPClient:
    """A single session with the Self-RAG MCP server."""

    def __init__(self):
        transport = PythonStdioTransport(
            script_path=str(RAG_SERVER_SCRIPT),
            python_cmd=MCP_PYTHON,
            # cwd matters: server.py adds its own directory to sys.path so its
            # tool modules resolve as top-level packages.
            cwd=str(RAG_SERVER_DIR),
            # Without this the subprocess gets only the SDK's fixed safe list of
            # variables. Locally that is survivable — settings fall back to
            # reading secret/.env off disk — but the image has no such file, so
            # every key would arrive empty. See config.rag_server_env.
            env=rag_server_env(),
        )
        self._client = Client(transport, timeout=RAG_TOOL_TIMEOUT_SECONDS)

    # ---- lifecycle ----
    async def connect(self) -> None:
        """Spawn the server subprocess and open the MCP session."""
        await self._client.__aenter__()

    async def disconnect(self) -> None:
        """Close the session and terminate the server."""
        await self._client.close()

    def is_connected(self) -> bool:
        return self._client.is_connected()

    async def __aenter__(self) -> "RagMCPClient":
        await self.connect()
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.disconnect()

    # ---- discovery ----
    async def list_tools(self) -> list[Tool]:
        """Every tool the server exposes, with its description and input schema.

        This is what populates the `mcp_tools` table and the tool switches in
        the UI — the tool list is read from the server, never hardcoded.
        """
        return await self._client.list_tools()

    # ---- invocation ----
    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None):
        """Invoke a tool by name.

        raise_on_error=False so a failing tool returns a result carrying the
        error instead of raising. A scanned PDF with no text layer, or a job id
        the server has forgotten, is something the agent should read and react
        to — not an exception that abandons the user's whole turn.
        """
        return await self._client.call_tool(
            name, arguments or {}, raise_on_error=False)
