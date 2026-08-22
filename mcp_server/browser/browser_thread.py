"""
One dedicated thread that owns the browser, and everything that touches it.

Playwright's synchronous API is not thread-safe in the ordinary sense — it is
thread-BOUND. Its objects are tied to the greenlet of the thread that created
them, and touching them from anywhere else raises

    greenlet.error: Cannot switch to a different thread

That is a problem here because FastMCP serves an async server and runs
synchronous tool functions on a worker threadpool. Nothing guarantees two tool
calls get the same worker, and shutdown runs on the main thread — so a browser
created while serving `open_url` may be driven, and will certainly be closed,
from a different thread than the one that made it.

The fix is to stop relying on which thread a call arrives on. Every operation
that touches the browser is queued onto this single long-lived thread and its
result handed back, so Playwright only ever sees one thread for the entire life
of the process. Callers stay completely synchronous and unaware.
"""

import queue
import threading
from concurrent.futures import Future

from logger import get_logger

log = get_logger("browser_thread")

_STOP = object()


class BrowserThread:
    """Runs submitted callables on one dedicated worker thread, in order."""

    def __init__(self):
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(
            target=self._serve, name="browser", daemon=True
        )
        self._thread.start()

    def _serve(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            func, args, kwargs, future = item
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(func(*args, **kwargs))
                except BaseException as exc:      # noqa: BLE001 — relayed to caller
                    future.set_exception(exc)

    def submit(self, func, *args, **kwargs):
        """Run func on the browser thread and return its result.

        Blocks until it finishes, and re-raises whatever it raised, so callers
        behave exactly as if they had called func directly.

        Calls are serialised by the queue, which is also what we want: two
        browser actions must never interleave on one page.
        """
        future: Future = Future()
        self._queue.put((func, args, kwargs, future))
        return future.result()

    def stop(self) -> None:
        """Stop the thread once its queued work is done."""
        self._queue.put(_STOP)
        self._thread.join(timeout=10)


_browser_thread: BrowserThread | None = None
_lock = threading.Lock()


def get_browser_thread() -> BrowserThread:
    """The process-wide browser thread, started on first use."""
    global _browser_thread
    if _browser_thread is None:
        with _lock:
            if _browser_thread is None:
                _browser_thread = BrowserThread()
                log.info("browser thread started")
    return _browser_thread


def run_on_browser_thread(func, *args, **kwargs):
    """Convenience wrapper for a single call."""
    return get_browser_thread().submit(func, *args, **kwargs)


def stop_browser_thread() -> None:
    """Shut the thread down. Anything using the browser must already be closed."""
    global _browser_thread
    with _lock:
        if _browser_thread is None:
            return
        _browser_thread.stop()
        _browser_thread = None
        log.info("browser thread stopped")
