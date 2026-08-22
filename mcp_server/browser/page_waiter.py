"""
"Is the page finished loading?" — the gate every action waits behind.

Perceiving a page that is still rendering produces garbage: half the controls are
missing, OCR reads skeleton placeholders, and clicks land on elements that move a
moment later. Every navigation and every click therefore waits here first.

Readiness is judged on TWO independent signals, because either one alone is wrong:

  NETWORK  no *blocking* request in flight. A blocking request is a FRESH one
           (started < STREAM_AGE_S ago) that is not a known stream. This
           distinction matters: a just-started data fetch (the spinner) should be
           waited for, but a websocket/poll/notification connection stays open
           forever and would hang us permanently. Endpoints seen open longer than
           STREAM_AGE_S are LEARNED as streams and ignored from then on.

  DOM      no DOM/text/attribute mutation for DOM_QUIET_MS. This catches SPA
           hydration where the node COUNT never changes but content does — a
           skeleton '00' becoming '01', a progress bar animating to 100%.

Waiting on networkidle alone hangs forever on any app with a poller; waiting on
DOM-stability alone returns early while data is still in flight.
"""

import time

import settings
from logger import get_logger

log = get_logger("page_waiter")

# Installed into every page/frame BEFORE its own scripts run, so we never miss an
# early mutation. Stamps window.__lastDomChange on every change, which Python then
# polls to ask "how long has the DOM been quiet?".
#
# add_init_script runs this as raw source — it does NOT call a function for you —
# so it must be a self-invoking IIFE. Written as a plain function it would define
# something and never start, leaving __lastDomChange undefined forever.
MUTATION_WATCHER_JS = """(() => {
  window.__lastDomChange = Date.now();
  const bump = () => { window.__lastDomChange = Date.now(); };
  const start = () => {
    if (!document.body) { requestAnimationFrame(start); return; }
    new MutationObserver(bump).observe(document.body, {
      subtree: true, childList: true, attributes: true, characterData: true });
  };
  start();
})();"""


class PageWaiter:
    """Tracks in-flight requests for one page and decides when it has settled."""

    def __init__(self, page):
        self.page = page

        # A SET of live requests, not a counter. This is essential: when we navigate
        # away from a page that had a pending fetch, that request's late 'failed'
        # event must remove only ITSELF. A counter would decrement the NEW page's
        # count to zero and report it idle while its real data was still loading.
        self._inflight = {}          # request -> (started_monotonic, url)
        self._stream_urls = set()    # endpoints learned to be long-open streams

        page.on("request", lambda r: self._inflight.__setitem__(r, (time.monotonic(), r.url)))
        page.on("requestfinished", lambda r: self._inflight.pop(r, None))
        page.on("requestfailed", lambda r: self._inflight.pop(r, None))
        page.on("framenavigated", self._on_frame_navigated)

    def _on_frame_navigated(self, frame):
        """Drop stale per-page requests on a new document, but KEEP learned streams."""
        if frame is self.page.main_frame:
            self._inflight.clear()

    def reset(self):
        """Forget in-flight requests — call before starting a fresh navigation."""
        self._inflight.clear()

    def _blocking_count(self) -> int:
        """How many in-flight requests should still make us wait."""
        now = time.monotonic()
        count = 0
        for _req, (started, url) in list(self._inflight.items()):
            if (now - started) >= settings.STREAM_AGE_S:
                self._stream_urls.add(url)      # learn it, ignore it from now on
                continue
            if url in self._stream_urls:
                continue
            count += 1
        return count

    def wait_settle(self, idle_ms: int = 450):
        """Wait for page STRUCTURE to stop changing before we read the DOM.

        Prevents the 'Execution context was destroyed' crash that happens when we
        perceive mid-navigation. Every timeout is swallowed — this never raises,
        because a slow page is a reason to look anyway, not to abort.
        """
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=8000)
        except Exception:
            pass
        try:
            # Deliberately short: apps with pollers never reach networkidle at all.
            self.page.wait_for_load_state("networkidle", timeout=2500)
        except Exception:
            pass
        try:
            # DOM stable = node count unchanged across two consecutive samples.
            prev = -1
            for _ in range(6):
                cur = self.page.evaluate("() => document.getElementsByTagName('*').length")
                if cur == prev:
                    break
                prev = cur
                self.page.wait_for_timeout(idle_ms)
        except Exception:
            try:
                self.page.wait_for_timeout(idle_ms)
            except Exception:
                pass

    def wait_until_ready(self) -> bool:
        """Wait until network AND DOM are both quiet. Returns False if the cap hit.

        The first visit to a streamy page costs up to STREAM_AGE_S while we learn
        its stream endpoint; every later visit is fast because it is then ignored.
        """
        deadline = time.time() + settings.READY_CAP_MS / 1000.0
        started = time.time()
        next_warn = settings.READY_WARN_MS

        while time.time() < deadline:
            try:
                # Also pumps Playwright events, which is what updates _inflight.
                self.page.wait_for_timeout(150)
            except Exception:
                break

            network_quiet = self._blocking_count() == 0
            try:
                last_change = self.page.evaluate("() => window.__lastDomChange || 0")
            except Exception:
                continue        # context destroyed mid-navigation -> not ready yet

            dom_quiet_ms = (time.time() * 1000.0) - last_change if last_change else 0
            if network_quiet and dom_quiet_ms >= settings.DOM_QUIET_MS:
                return True

            elapsed_ms = (time.time() - started) * 1000.0
            if elapsed_ms >= next_warn:
                log.warning("still waiting %.0fs (dom quiet %.0fms, %d blocking requests)",
                            elapsed_ms / 1000.0, dom_quiet_ms, self._blocking_count())
                next_warn += 3000

        log.warning("hit %dms readiness cap — proceeding with current state",
                    settings.READY_CAP_MS)
        return False
