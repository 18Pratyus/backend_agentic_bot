"""Pull screenshot filenames out of tool replies so the UI can show them.

The browser server writes each screenshot to disk and names it in its reply,
prefixed with SCREENSHOT_SAVED:. This module finds those names and collects
them, in the order they were taken, so the chat can render them inline.

Filenames only ever come from our own server, but they are still validated
before use: they end up in a filesystem path, and a name containing ".." or a
slash would read a file outside the screenshots directory.
"""

import re

# Must match mcp_server/mcp_tools/browser_tools/take_screenshot.py
SAVED_PREFIX = "SCREENSHOT_SAVED:"

# proof-20260821-192613-205.png — timestamped name, no path separators.
_FILENAME = re.compile(r"^proof-\d{8}-\d{6}-\d{3}\.png$")

_LINE = re.compile(rf"{re.escape(SAVED_PREFIX)}\s*(\S+)")


def is_safe_filename(name: str) -> bool:
    """True if `name` is a screenshot filename and nothing else.

    Rejects traversal ("../../secret"), absolute paths and anything not matching
    the exact shape the server produces.
    """
    return bool(name) and _FILENAME.match(name) is not None


def extract_screenshots(tool_reply: str | None) -> list[str]:
    """Return every screenshot filename named in one tool reply."""
    if not tool_reply:
        return []
    return [name for name in _LINE.findall(tool_reply) if is_safe_filename(name)]


def strip_markers(text: str | None) -> str:
    """Remove the SCREENSHOT_SAVED lines from text shown to a human.

    The marker is plumbing for the UI, not something a user should read.
    """
    if not text:
        return ""
    kept = [ln for ln in text.splitlines() if SAVED_PREFIX not in ln]
    return "\n".join(kept).strip()
