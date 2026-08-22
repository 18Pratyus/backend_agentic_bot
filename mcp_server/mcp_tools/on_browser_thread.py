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

from browser.browser_thread import get_browser_thread


def on_browser_thread(func):
    """Return a wrapper that executes `func` on the browser thread."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return get_browser_thread().submit(func, *args, **kwargs)

    return wrapper
