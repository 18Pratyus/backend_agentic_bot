"""
Logging for the MCP server.

IMPORTANT — everything goes to STDERR, never stdout.

This server talks MCP over stdio: stdout carries JSON-RPC frames and nothing else.
A stray print() or a logging handler pointed at stdout corrupts the protocol stream
and the client drops the connection with a parse error that looks nothing like the
real cause. Logging to stderr keeps the messages visible in the terminal while
leaving stdout clean for the protocol.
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

        # These libraries are extremely chatty at INFO/DEBUG and would bury our own
        # step-by-step trace. easyocr and ultralytics in particular print per-inference.
        for noisy in ("asyncio", "httpcore", "httpx", "urllib3", "PIL",
                      "easyocr", "ultralytics", "playwright", "huggingface_hub",
                      "filelock", "matplotlib"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        _CONFIGURED = True
    return logging.getLogger(name)
