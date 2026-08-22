"""
Browser automation MCP server.

Run as a stdio subprocess by mcp_client. Everything it exposes drives ONE real
Chromium window, which stays alive for the whole connection so a multi-step task
(open a site, log in, prove it worked) keeps its session between tool calls.

Start it directly for a quick manual check:
    cd mcp_server && ../venv/bin/python server.py
"""

import sys
from pathlib import Path

# The tool modules import as top-level packages (`browser`, `perception`,
# `settings`). Adding this file's directory to sys.path means the server runs the
# same way whether it is launched from here or spawned from another directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastmcp import FastMCP                       # noqa: E402

from browser.browser_session import close_session  # noqa: E402
from browser.browser_thread import (               # noqa: E402
    run_on_browser_thread,
    stop_browser_thread,
)
from logger import get_logger                      # noqa: E402
from mcp_tools.registry import register_all        # noqa: E402

log = get_logger("server")

mcp = FastMCP("browser-automation")
register_all(mcp)


if __name__ == "__main__":
    try:
        mcp.run()
    finally:
        # Chromium is a child process; without this an interrupted run leaves an
        # orphaned browser window (and its profile lock) behind.
        #
        # It MUST be closed on the browser thread. This block runs on the main
        # thread, and Playwright refuses to be touched from a thread other than
        # the one that created it — closing directly here raises
        # greenlet.error and leaves the browser running anyway.
        try:
            run_on_browser_thread(close_session)
        except Exception as exc:
            log.warning("could not close browser session cleanly: %s", exc)
        stop_browser_thread()
