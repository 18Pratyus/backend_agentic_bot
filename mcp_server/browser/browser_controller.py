"""
HANDS + EYES — one persistent Playwright browser.

Holds a single browser/page alive for the whole session, because state MUST
survive across tool calls: `open_url` then `type_text` then `click_element` are
three separate MCP requests that have to land on the SAME logged-in page.

Exposes only raw browser primitives. It has no idea what an "element" is — that
meaning is added by the perception layer above it. Clicking is by COORDINATE only
(`click_xy`); there is deliberately no click-by-selector method, because selectors
are exactly what this design replaces.

Uses Playwright's SYNC api. That is safe here, and only here: this server runs as
its own stdio subprocess, so there is no asyncio event loop to block. The same
code called from the host-app's async FastAPI handlers would deadlock.
"""

import re

from playwright.sync_api import sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from PIL import Image

import settings
from logger import get_logger
from browser.page_waiter import PageWaiter, MUTATION_WATCHER_JS

log = get_logger("browser")

# Matches a URL that already carries a scheme (http:, https:, file:, about:, data:).
# Per RFC 3986 a scheme is a letter followed by letters/digits/+/-/. then a colon.
_HAS_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:")


def _with_scheme(url: str) -> str:
    """Add https:// to a bare host, and leave anything already schemed alone.

    Testing only for "http" is not enough: it turns file:///tmp/x.html into
    https://file:///tmp/x.html, which silently lands on a browser error page
    instead of failing loudly.
    """
    url = (url or "").strip()
    return url if _HAS_SCHEME.match(url) else f"https://{url}"


class BrowserController:
    def __init__(self):
        log.info("launching chromium ...")
        self._playwright = sync_playwright().start()
        self.browser = self._playwright.chromium.launch(
            headless=settings.HEADLESS,
            slow_mo=settings.SLOW_MO_MS,
        )
        self.context = self.browser.new_context(
            viewport=settings.VIEWPORT,
            device_scale_factor=settings.DEVICE_SCALE_FACTOR,
        )
        # Must be registered before any navigation so every document gets it.
        self.context.add_init_script(MUTATION_WATCHER_JS)

        self.page = self.context.new_page()
        self.waiter = PageWaiter(self.page)
        log.info("browser ready")

    # ---- navigation ----
    def navigate(self, url: str) -> str:
        """Go to a URL and wait until it is genuinely ready. Returns the final URL."""
        url = _with_scheme(url)

        log.info("navigate -> %s", url)
        self.waiter.reset()
        try:
            self.page.goto(url, wait_until="domcontentloaded",
                           timeout=settings.NAV_TIMEOUT_MS)
        except PlaywrightTimeout:
            # A timeout here is common and usually harmless — the document is
            # typically usable even when some sub-resource never finishes.
            log.warning("goto timed out; continuing with whatever loaded")

        self.waiter.wait_settle()        # structure ready
        self.waiter.wait_until_ready()   # data ready
        return self.page.url

    def go_back(self) -> str:
        self.page.go_back(wait_until="domcontentloaded")
        self.waiter.wait_settle()
        self.waiter.wait_until_ready()
        return self.page.url

    def current_url(self) -> str:
        return self.page.url

    def title(self) -> str:
        try:
            return self.page.title()
        except Exception:
            return ""

    # ---- eyes ----
    def screenshot(self, path) -> Image.Image:
        """Capture the current viewport and return it as a PIL image."""
        self.page.screenshot(path=str(path))
        return Image.open(path)

    def screenshot_full_page(self, path):
        """Capture the ENTIRE scrollable page — used for proof, not for perception.

        Perception must never use this: the detector needs viewport-sized frames
        whose coordinates map 1:1 onto where the mouse can actually click.
        """
        self.page.screenshot(path=str(path), full_page=True)
        return path

    def evaluate(self, js, arg=None):
        """Run JavaScript in the page. Used by the DOM inventory/mapper layers."""
        return self.page.evaluate(js, arg)

    def visible_text(self) -> str:
        """All text a human can actually read on the page.

        innerText rather than textContent, deliberately: innerText respects CSS,
        so it excludes display:none content and collapses whitespace the way the
        browser renders it. textContent would return hidden template markup and
        script contents as if they were on screen.
        """
        try:
            return self.evaluate("() => document.body ? document.body.innerText : ''") or ""
        except Exception as ex:
            log.warning("could not read page text: %s", ex)
            return ""

    # ---- hands ----
    def click_xy(self, x: int, y: int):
        """Click a viewport coordinate, then wait for whatever it triggered."""
        log.info("click at (%s, %s)", x, y)
        self.page.mouse.move(x, y)
        self.page.wait_for_timeout(250)      # let hover/focus styles apply first
        self.page.mouse.click(x, y)
        self.waiter.wait_settle()            # any navigation/render
        self.waiter.wait_until_ready()       # any fetch this click started
        self._close_stray_tabs()

    def type_text(self, text: str):
        """Type into whatever is currently focused."""
        self.page.keyboard.type(text, delay=40)

    def clear_and_type(self, text: str):
        """Replace the focused field's contents rather than appending to them.

        Without the select-all + delete, re-typing into a pre-filled field produces
        'studentStudent' — a class of bug that is invisible until a login fails.
        """
        self.page.evaluate(
            "() => { const e = document.activeElement; "
            "if (e && typeof e.select === 'function') e.select(); }")
        self.page.keyboard.press("Delete")
        self.page.keyboard.type(text, delay=40)

    def press_key(self, key: str):
        """Press a single key (Enter, Tab, Escape, ...) and wait for the result."""
        self.page.keyboard.press(key)
        self.waiter.wait_settle()
        self.waiter.wait_until_ready()
        self._close_stray_tabs()

    def select_option(self, aid: int, label: str) -> list:
        """Choose an option in a native <select>, by its visible label.

        This is the one interaction that CANNOT be done by clicking a coordinate.
        A native dropdown renders as an operating-system menu that is not part of
        the page: it never appears in a screenshot, so vision cannot see the
        options, and a click at where an option appears to be would land on the
        page underneath it. Playwright drives the element directly instead.

        Targeted by data-aid rather than a CSS selector — same stable identity the
        rest of the server uses.
        """
        return self.page.select_option(f'[data-aid="{aid}"]', label=label)

    def set_checkbox(self, aid: int, checked: bool):
        """Set a checkbox/radio to an explicit state.

        `check()`/`uncheck()` are used rather than a click because they are
        idempotent: asking for checked when it is already checked leaves it
        checked, where a click would silently toggle it OFF. An agent that
        re-tries a step must not undo its own work.
        """
        locator = self.page.locator(f'[data-aid="{aid}"]')
        if checked:
            locator.check()
        else:
            locator.uncheck()
        self.waiter.wait_settle()

    def scroll_by(self, delta_y: int):
        self.page.evaluate("(d) => window.scrollBy(0, d)", delta_y)
        self.wait(settings.SCROLL_SETTLE_MS)

    def scroll_to_top(self):
        self.page.evaluate("() => window.scrollTo(0, 0)")
        self.wait(300)

    def wait(self, ms: int):
        """Pause. Wrapped so perception modules never touch `page` directly."""
        try:
            self.page.wait_for_timeout(ms)
        except Exception:
            pass

    # ---- viewport geometry (perception needs these to plan a full-page scan) ----
    def viewport_height(self) -> int:
        return int(self.evaluate("() => window.innerHeight"))

    def scroll_y(self) -> int:
        return int(self.evaluate("() => Math.round(window.scrollY)"))

    def page_height(self) -> int:
        return int(self.evaluate("() => document.documentElement.scrollHeight"))

    # ---- safety ----
    def _close_stray_tabs(self):
        """A click can open a tab we never asked for (target=_blank, social links).

        Left open, the next action would still target the original page while the
        user watches an unrelated tab — so close anything that is not our page.
        """
        for p in list(self.context.pages):
            if p is not self.page:
                log.info("closing unexpected tab: %s", p.url[:60])
                try:
                    p.close()
                except Exception:
                    pass

    def close(self):
        log.info("closing browser")
        try:
            self.browser.close()
        finally:
            self._playwright.stop()
