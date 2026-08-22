"""
The single place where RAG tools are registered with the MCP server.

Adding a capability is two steps and nothing else:
    1. write mcp_tools/rag_tools/<name>.py with one function in it
    2. import it here and add it to the list below

Same shape as the browser server's registry, for the same reason: the whole
tool surface stays readable in one screen instead of hiding behind decorators
in a dozen modules.

Unlike the browser tools, none of these are wrapped. The browser needs every
call pinned to the one thread that owns Playwright; nothing here holds that
kind of state, so the tools are plain functions and FastMCP may serve them on
whatever worker it likes.
"""

from fastmcp import FastMCP

# --- Ingestion: document in, vectors out (run in this order) ---
from .rag_tools.extract_document import extract_document
from .rag_tools.chunk_document import chunk_document
from .rag_tools.embed_and_store import embed_and_store

# --- Retrieval: what the knowledge base is actually for ---
from .rag_tools.search_knowledge_base import search_knowledge_base

# --- Job bookkeeping and lifecycle ---
from .rag_tools.get_job_progress import get_job_progress
from .rag_tools.delete_knowledge_base import delete_knowledge_base


def register_all(mcp: FastMCP) -> None:
    """Register every RAG tool with the given FastMCP server instance."""
    rag_tools = [
        # Ingestion
        extract_document,
        chunk_document,
        embed_and_store,
        # Retrieval
        search_knowledge_base,
        # Bookkeeping
        get_job_progress,
        delete_knowledge_base,
    ]

    for tool in rag_tools:
        mcp.tool(tool)
