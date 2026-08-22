"""
Where the MCP servers live and how to reach them.

Two servers, deliberately separate (see each server's module docstring):
  mcp_server/  browser automation — stateful, owns a Chromium window
  rag_server/  Self-RAG — stateless between jobs, owns no OS resources
"""

import sys
from pathlib import Path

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
