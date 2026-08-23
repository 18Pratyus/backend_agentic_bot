"""A single always-current frame of what the browser is looking at.

A browser task can run for a minute or more, and until it finishes the user
sees nothing at all — the final screenshot only arrives with the tool's return
value, because that return value IS the only channel back. Pushing frames
mid-task would need a socket the subprocess does not have.

So instead of pushing, this leaves something to be pulled: after each tool
runs, if the page's URL changed, overwrite one fixed file. The host-app serves
that file, and the UI re-requests it on a timer while it waits. No new
transport, no new process, no message passing.

Only on URL change, deliberately. Capturing after every action would rewrite
the file dozens of times while the agent types into one form, all of it the
same picture, for nothing. A new URL is the moment where the picture genuinely
became different.
"""

import json
import os

import settings
from logger import get_logger

log = get_logger("live_view")

LIVE_FRAME = settings.SHOTS_DIR / "live.png"
LIVE_STATUS = settings.SHOTS_DIR / "live.json"

# Module-level, not per-session: there is exactly one browser in this process,
# so there is exactly one "last URL we captured".
_last_url: str | None = None

# What each tool is doing, in the user's words rather than the function name.
# Anything not listed here simply produces no status line, which is better than
# inventing a description for a tool nobody thought about.
_TOOL_LABELS = {
    "open_url": "Opening the page",
    "go_back": "Going back",
    "click_element": "Clicking",
    "type_into_element": "Typing",
    "press_key": "Pressing a key",
    "select_option": "Choosing an option",
    "set_checkbox": "Ticking a box",
    "scroll_page": "Scrolling",
    "observe_page": "Looking at the page",
    "read_page_text": "Reading the page",
    "take_screenshot": "Capturing proof",
}


def reset() -> None:
    """Forget the last URL so the next tool call captures a frame.

    Called when a browser session starts. Without it, a second task that begins
    on the same URL as the first one ended would capture nothing, and the user
    would sit watching a stale frame from the previous task.
    """
    global _last_url
    _last_url = None


def capture_if_url_changed(tool_name: str) -> None:
    """Refresh the live frame if the browser moved to a different URL.

    Never raises. This is decoration around the real work — a failure to write
    a preview must not turn a successful browser action into a failed one, so
    every error is swallowed and logged.
    """
    global _last_url

    try:
        # Imported here, not at module scope: browser_session imports settings
        # and the controller, and importing it at load time would make this
        # module part of that cycle.
        from browser.browser_session import get_session, has_session

        # has_session first: get_session() would LAUNCH Chromium, and a preview
        # must never be the thing that starts a browser.
        if not has_session():
            return
        session = get_session()

        url = session.browser.current_url()
        if not url or url == _last_url:
            return

        _last_url = url

        # Written to a temp name and then moved into place. os.replace is
        # atomic, so a reader polling this file always sees either the old
        # complete frame or the new complete frame — never a half-written one.
        temp = LIVE_FRAME.with_suffix(".png.tmp")
        session.browser.screenshot(temp)
        os.replace(temp, LIVE_FRAME)

        label = _TOOL_LABELS.get(tool_name)
        status = {
            "url": url,
            "title": session.browser.title(),
            "action": label,
            # Lets the UI tell a genuinely new frame from the one it already
            # has, without comparing image bytes.
            "captured_at": os.path.getmtime(LIVE_FRAME),
        }
        status_temp = LIVE_STATUS.with_suffix(".json.tmp")
        status_temp.write_text(json.dumps(status))
        os.replace(status_temp, LIVE_STATUS)

    except Exception as error:  # noqa: BLE001 — see docstring
        log.debug("live frame skipped: %s", error)
