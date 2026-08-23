"""Decorator that runs a tool on the dedicated browser thread.

Applied to every browser tool at registration time. Without it a tool body runs
on whichever FastMCP worker thread happened to serve the request, and Playwright
raises `greenlet.error: Cannot switch to a different thread` as soon as two calls
land on different workers. See browser/browser_thread.py for the full reasoning.

functools.wraps matters more than usual here: FastMCP builds each tool's JSON
schema by inspecting its signature, and inspect.signature follows __wrapped__.
Without it every tool would be published as taking (*args, **kwargs) and the
model would have no idea what to pass.
"""

import functools

import live_view
from browser.browser_thread import get_browser_thread


def on_browser_thread(func):
    """Return a wrapper that executes `func` on the browser thread."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return get_browser_thread().submit(_with_live_frame, func, *args, **kwargs)

    return wrapper


def _with_live_frame(func, *args, **kwargs):
    """Run the tool, then refresh the live preview if the page moved.

    Sits here because every browser tool already passes through this decorator,
    so one hook covers all of them — and it runs on the browser thread, which is
    the only thread allowed to touch Playwright at all.

    The capture happens AFTER the tool and outside its result path: the tool's
    return value is passed straight back untouched, and live_view swallows its
    own errors, so nothing about this can turn a working action into a failure.
    """
    result = func(*args, **kwargs)

    # Belt and braces. live_view already swallows its own errors, but this
    # guarantee must not depend on it continuing to: the preview is decoration,
    # and NOTHING about it may turn a browser action the user asked for into a
    # failure. Catching here makes that true regardless of what live_view does.
    try:
        if func.__name__ == "close_browser":
            # No browser left to photograph, and the next session must not be
            # compared against a URL from the last one.
            live_view.reset()
        else:
            live_view.capture_if_url_changed(func.__name__)
    except Exception:  # noqa: BLE001 — see above
        pass

    return result
