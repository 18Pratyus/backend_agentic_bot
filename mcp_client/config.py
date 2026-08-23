"""
Where the MCP servers live and how to reach them.

Two servers, deliberately separate (see each server's module docstring):
  mcp_server/  browser automation — stateful, owns a Chromium window
  rag_server/  Self-RAG — stateless between jobs, owns no OS resources
"""

import os
import sys
from pathlib import Path

from mcp.client.stdio import get_default_environment

BACKEND_DIR = Path(__file__).resolve().parent.parent

MCP_SERVER_DIR = BACKEND_DIR / "mcp_server"
MCP_SERVER_SCRIPT = MCP_SERVER_DIR / "server.py"

RAG_SERVER_DIR = BACKEND_DIR / "rag_server"
RAG_SERVER_SCRIPT = RAG_SERVER_DIR / "server.py"

# The interpreter used to spawn the server. sys.executable keeps the subprocess in
# the SAME venv as the host-app, which is what we want: playwright, torch and
# fastmcp are all installed there. Point this elsewhere only if the server is ever
# moved into its own environment.
MCP_PYTHON = sys.executable

# stdio: the server runs as a local subprocess and we talk over its stdin/stdout.
# Chosen because the browser must run on the same machine as the user who is
# watching it. Switch to an HTTP transport only if the browser moves to a remote
# host, which would also mean the user can no longer see the window.
TRANSPORT = "stdio"

# An MCP stdio subprocess does NOT inherit our environment. The SDK passes only
# a fixed safe list (HOME, LOGNAME, PATH, SHELL, TERM, USER on POSIX — see
# mcp/client/stdio/__init__.py), so anything set for the container is invisible
# to the server unless forwarded here by name. The RAG server never noticed:
# its settings fall back to reading secret/.env off disk. The browser server has
# no such fallback, and both of these are load-bearing for it in a container:
#
#   PLAYWRIGHT_BROWSERS_PATH  where Chromium actually lives. The playwright
#       base image installs to /ms-playwright and points this there; without it
#       the server looks in ~/.cache/ms-playwright, finds nothing, and every
#       browser tool fails with "Executable doesn't exist at ...".
#   BROWSER_HEADLESS  a deployed container has no display server, so a headed
#       launch cannot work there.
BROWSER_ENV_PASSTHROUGH = ("PLAYWRIGHT_BROWSERS_PATH", "BROWSER_HEADLESS")


def browser_server_env() -> dict[str, str]:
    """The environment to spawn the browser MCP server with.

    Starts from the SDK's own safe default rather than os.environ, so this
    forwards exactly what the browser needs and nothing more.
    """
    env = get_default_environment()
    for name in BROWSER_ENV_PASSTHROUGH:
        value = os.environ.get(name)
        if value is not None:
            env[name] = value
    return env

# The browser is slow by nature: a full-page perception pass runs YOLO plus OCR on
# every viewport, and a first-ever run also downloads the ~850MB detection model.
# The default MCP timeout is far too short for that and would abort mid-task.
TOOL_TIMEOUT_SECONDS = 300.0

# The RAG server's slow step is embedding: one call per batch of chunks, and a
# long document is many batches, each retried with backoff if the provider
# rate-limits. This ceiling is sized for the largest allowed document (200,000
# characters) rather than a typical one — timing out mid-ingestion leaves a
# knowledge base holding half a document, which is worse than a slow job.
RAG_TOOL_TIMEOUT_SECONDS = 900.0
