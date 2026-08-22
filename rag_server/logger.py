"""
Logging for the Self-RAG MCP server.

IMPORTANT — everything goes to STDERR, never stdout.

Same constraint as the browser server: this process talks MCP over stdio, so
stdout carries JSON-RPC frames and nothing else. One print() to stdout corrupts
the stream and the client drops the connection with a parse error that points
nowhere near the real cause.
"""

import logging
import sys

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stderr)      # stderr — see module docstring
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-5s | %(name)-18s | %(message)s", "%H:%M:%S"))

        root = logging.getLogger()
        root.setLevel(logging.INFO)
        root.addHandler(handler)

        # The Google and Pinecone SDKs log every HTTP request at INFO, which
        # would bury the per-step trace this server exists to make readable.
        for noisy in ("httpcore", "httpx", "urllib3", "google", "google_genai",
                      "pinecone", "asyncio", "filelock",
                      # FastMCP's own transport chatter: one line per request,
                      # plus a worker banner on every spawn.
                      "mcp.server.lowlevel.server", "docket", "FastMCP"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        _CONFIGURED = True
    return logging.getLogger(name)
