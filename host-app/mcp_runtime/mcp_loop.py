"""
A single, long-lived asyncio event loop that owns every MCP connection.

Why this exists at all:

The business logic is synchronous (send_message -> run_agent_turn -> graph.invoke),
and FastAPI runs those routes in a threadpool. The MCP client is asynchronous. The
obvious bridge — asyncio.run(...) around each call — is wrong here, and quietly so:
asyncio.run creates a fresh loop and destroys it on return. An MCP stdio client
binds its subprocess pipes to the loop that opened them, so tearing that loop down
kills the connection, which kills the server subprocess, which kills the browser.
Every tool call would start from a blank browser and any login would be lost
between one call and the next.

So instead one daemon thread owns one loop for the whole process lifetime, and
synchronous callers submit coroutines onto it with run_coroutine_threadsafe. The
connection — and the logged-in browser behind it — outlives individual calls.
"""

import asyncio
import logging
import threading
from concurrent.futures import Future
from typing import Any, Coroutine

log = logging.getLogger(__name__)

_loop: asyncio.AbstractEventLoop | None = None
_thread: threading.Thread | None = None
_lock = threading.Lock()


def _run_loop_forever(loop: asyncio.AbstractEventLoop) -> None:
    asyncio.set_event_loop(loop)
    loop.run_forever()


def get_loop() -> asyncio.AbstractEventLoop:
    """Return the shared loop, starting its thread on first use.

    Double-checked under a lock: two requests arriving together must not each
    start a loop, or they would end up with separate browsers and each would
    think the other's login never happened.
    """
    global _loop, _thread
    if _loop is not None:
        return _loop

    with _lock:
        if _loop is not None:
            return _loop
        loop = asyncio.new_event_loop()
        thread = threading.Thread(
            target=_run_loop_forever,
            args=(loop,),
            name="mcp-loop",
            daemon=True,   # never block interpreter shutdown on this thread
        )
        thread.start()
        _loop, _thread = loop, thread
        log.info("MCP event loop started")
        return _loop


def run_coroutine(coro: Coroutine[Any, Any, Any], timeout: float | None = None) -> Any:
    """Run a coroutine on the shared loop from synchronous code and wait for it.

    Exceptions raised inside the coroutine propagate to the caller unchanged, so
    callers can handle MCP failures with ordinary try/except.
    """
    future: Future = asyncio.run_coroutine_threadsafe(coro, get_loop())
    return future.result(timeout=timeout)


def shutdown() -> None:
    """Stop the loop and its thread. Called on application shutdown.

    Anything still running on the loop — an open MCP connection, and therefore a
    browser subprocess — should be closed by its owner BEFORE this is called;
    this only tears down the loop itself.
    """
    global _loop, _thread
    with _lock:
        if _loop is None:
            return
        _loop.call_soon_threadsafe(_loop.stop)
        if _thread is not None:
            _thread.join(timeout=5)
        _loop.close()
        _loop, _thread = None, None
        log.info("MCP event loop stopped")
