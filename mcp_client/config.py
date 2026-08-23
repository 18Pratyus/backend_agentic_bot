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
# mcp/client/stdio/__init__.py), so ANY setting the container provides is
# invisible to a server unless forwarded here by name.
#
# This is invisible in local development, which is why it bites only on deploy:
# locally each server falls back to reading secret/.env off disk, so a stripped
# variable costs nothing. In the image that file is deliberately absent
# (.dockerignore keeps secrets out of layers) and configuration arrives purely
# as environment — so the fallback finds nothing and the strip becomes fatal.
#
# Anything a server reads from os.environ must appear in its list below.
# Adding a setting to secret/.env alone is NOT enough to make it reach one.

#   PLAYWRIGHT_BROWSERS_PATH  where Chromium actually lives. Set by the
#       Dockerfile; without it the server looks in ~/.cache/ms-playwright,
#       finds nothing, and every browser tool fails with "Executable doesn't
#       exist at ...".
#   BROWSER_HEADLESS  a deployed container has no display server, so a headed
#       launch cannot work there.
BROWSER_ENV_PASSTHROUGH = ("PLAYWRIGHT_BROWSERS_PATH", "BROWSER_HEADLESS")

# Every name rag_server/settings.py resolves through its _env() helper. Kept
# deliberately narrow rather than forwarding the whole environment: the browser
# server has no business holding a Pinecone key, nor this one a browser path.
RAG_ENV_PASSTHROUGH = (
    "GEMINI_API_KEY",
    "PINECONE_API_KEY",
    "PINECONE_INDEX_NAME",
    "PINECONE_CLOUD",
    "PINECONE_REGION",
    "RAG_EMBEDDING_MODEL",
    "RAG_EMBEDDING_DIMENSION",
)


def _subprocess_env(names: tuple[str, ...]) -> dict[str, str]:
    """The SDK's safe default environment plus the named variables.

    Built from the safe default rather than a copy of os.environ so each server
    receives exactly what it needs and nothing more.
    """
    env = get_default_environment()
    for name in names:
        value = os.environ.get(name)
        if value is not None:
            env[name] = value
    return env


def browser_server_env() -> dict[str, str]:
    return _subprocess_env(BROWSER_ENV_PASSTHROUGH)


def rag_server_env() -> dict[str, str]:
    return _subprocess_env(RAG_ENV_PASSTHROUGH)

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
