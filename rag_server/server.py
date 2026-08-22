"""
Self-RAG MCP server.

Run as a stdio subprocess by mcp_client. Everything it exposes turns a user's
own documents into a private, searchable knowledge base: read the file, cut it
into overlapping chunks, embed those, store them in that user's Pinecone
namespace — and later, find the passages that answer a question.

Deliberately a SEPARATE server from mcp_server/ (browser automation), not more
tools bolted onto it. Two reasons:

  isolation   The browser server owns a Chromium process and ~3GB of vision
              models. RAG needs neither, and should not pay for them to start.
  lifecycle   A browser session is stateful and must live for a whole task.
              These tools are stateless between jobs (job_state.py holds only
              in-flight scratch), so this server can be restarted at any time
              without losing anything a user cares about.

This process has hands, not a brain: it does not decide chunk sizes, plan jobs
or choose namespaces. Those are the host-app's (business_logic/rag/), and they
arrive here as tool arguments.

Start it directly for a quick manual check:
    cd rag_server && python server.py
"""

import sys
from pathlib import Path

# The tool modules import as top-level packages (`extraction`, `chunking`,
# `embedding`, `vectorstore`, `settings`, `job_state`). Adding this file's
# directory to sys.path means the server runs the same way whether it is
# launched from here or spawned from another directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastmcp import FastMCP                    # noqa: E402

from logger import get_logger                  # noqa: E402
from mcp_tools.registry import register_all     # noqa: E402

log = get_logger("server")

mcp = FastMCP("self-rag")
register_all(mcp)


if __name__ == "__main__":
    # No teardown block, unlike the browser server: this process owns no child
    # processes and no OS resources that outlive it. Everything durable is
    # already in Pinecone or SQLite by the time a tool call returns.
    mcp.run()
