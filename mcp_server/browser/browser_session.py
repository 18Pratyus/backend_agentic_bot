"""
The ONE live browser session, shared by every tool call.

Why this exists: MCP tools are stateless functions, but a browsing task is not.
"open the site", "type the username", "click Sign in" arrive as three separate
tool calls and must all land on the same page, with the same cookies, and with the
same understanding of what "#7" refers to. This module is that shared memory.

It holds two things:
  * the live browser (so the session/login survives between calls)
  * the LAST PERCEIVED element list (so tools can accept a small integer id
    instead of the agent having to pass coordinates or selectors around)

The browser is created lazily on first use — importing this module must never
launch Chromium, or merely listing the available tools would open a window.
"""

import settings
from logger import get_logger
from browser.browser_controller import BrowserController
from perception import page_perceiver
from perception.element import Element
from perception.page_fingerprint import fingerprint

log = get_logger("session")


class ElementNotPerceived(Exception):
    """Raised when a tool references an element id that is not in the current page.

    Almost always means the agent skipped `observe_page`, or the page changed and
    the old ids are stale. Both are recoverable by observing again, so the message
    says so — the agent reads it and self-corrects.
    """


class BrowserSession:
    def __init__(self):
        self.browser = BrowserController()
        self.elements: list[Element] = []
        self._fingerprint: str | None = None    # structure the cached elements belong to

    # ---- perception ----
    def observe(self, force: bool = False) -> list[Element]:
        """Perceive the page, reusing the previous scan when nothing structural moved.

        A full pass runs YOLO and OCR over every viewport of the page and is by far
        the most expensive thing this server does. But most re-observations happen
        after typing into a field, which changes the page's DATA and not its
        STRUCTURE — so the previous element list is still entirely valid and only
        the live values need re-reading.

        The fingerprint decides. Same structure => light refresh; anything else,
        including a failure to compute it, => full re-scan.
        """
        current = fingerprint(self.browser)

        if not force and self.elements and current == self._fingerprint:
            log.info("page structure unchanged -> light refresh")
            page_perceiver.light_refresh(self.browser, self.elements)
            return self.elements

        log.info("new or changed page -> full scan")
        self.elements = page_perceiver.perceive_page(self.browser)
        # Re-read AFTER perceiving: the scan scrolls the page, and on a lazy-loading
        # page that can itself add controls. Taking the fingerprint from the
        # pre-scan state would cache elements under a signature that no longer
        # matches, and every later observe would needlessly full-scan.
        self._fingerprint = fingerprint(self.browser)
        return self.elements

    def invalidate(self):
        """Forget the cached elements — call after anything that changes the page.

        Both halves matter: the ids belong to a page that may be gone, and the
        fingerprint must not survive to make a future observe think it can reuse them.
        """
        self.elements = []
        self._fingerprint = None

    def describe(self) -> str:
        """Human/agent-readable summary of what is currently on the page."""
        return page_perceiver.describe_elements(self.browser, self.elements)

    def refresh_values(self):
        """Cheap re-read of input values, without a full re-perception."""
        page_perceiver.refresh_values(self.browser, self.elements)

    # ---- element lookup ----
    def find(self, element_id: int) -> Element:
        """Get a perceived element by id, or explain how to recover."""
        for element in self.elements:
            if element.id == element_id:
                return element
        if not self.elements:
            raise ElementNotPerceived(
                f"No element #{element_id}: the page has not been observed yet. "
                "Call observe_page first to see what is available.")
        available = ", ".join(f"#{e.id}" for e in self.elements[:25])
        raise ElementNotPerceived(
            f"No element #{element_id} on the current page. "
            f"Available ids: {available}"
            f"{' ...' if len(self.elements) > 25 else ''}. "
            "If the page changed, call observe_page again to refresh the ids.")

    def click_point_for(self, element: Element):
        """Live click coordinate for an element, re-perceived at action time."""
        return page_perceiver.locate_for_action(self.browser, element)

    def close(self):
        self.browser.close()
        self.invalidate()


# ---- module-level singleton -------------------------------------------------
# One browser per server process. The MCP server is spawned per client connection,
# so this is naturally scoped to one user's session.
_session: BrowserSession | None = None


def get_session() -> BrowserSession:
    """Return the live session, launching the browser on first use."""
    global _session
    if _session is None:
        log.info("starting a new browser session")
        _session = BrowserSession()
    return _session


def has_session() -> bool:
    """True if a browser is currently open (without starting one to find out)."""
    return _session is not None


def close_session():
    """Close the browser and forget the session. Safe to call when none is open."""
    global _session
    if _session is not None:
        _session.close()
        _session = None
        log.info("browser session closed")
