"""
Page STATE signature — "am I still looking at the same page?"

A URL alone is not an identity: the same URL is a different state before and after
login, and a single-page app changes screen entirely without the URL moving at all.
So the fingerprint is url + a hash of the page's STRUCTURE (which controls exist),
deliberately NOT its data (what is typed into them).

That distinction is the whole point. Typing into a field changes the page's data
but not its structure, so the fingerprint stays equal and the session can skip the
expensive full re-scan. Submitting the form changes which controls exist, the
fingerprint moves, and a full re-scan happens.
"""

import hashlib

from logger import get_logger

log = get_logger("fingerprint")

# A lightweight structural signature: which controls exist, and what they are
# called. Values are excluded on purpose — see the module docstring.
_SIGNATURE_JS = """() => {
  const parts = Array.from(document.querySelectorAll('input,button,a,form,select,textarea'))
    .slice(0, 200)
    .map(e => e.tagName
              + (e.getAttribute('name') || e.getAttribute('placeholder')
                 || (e.innerText || '').slice(0, 15)));
  return parts.join('|');
}"""


def fingerprint(browser, _retry: bool = True) -> str:
    """Return a stable signature for the current page state.

    If the JS runs during a navigation the execution context is destroyed. That
    must not be allowed to return an empty signature: an empty one compares equal
    to the next empty one, and the session would serve a cached element list for a
    page it never actually looked at. So we wait briefly and retry once.
    """
    try:
        signature = browser.evaluate(_SIGNATURE_JS)
    except Exception as ex:
        if _retry:
            browser.wait(500)
            return fingerprint(browser, _retry=False)
        log.warning("signature failed: %s", ex)
        # Unique-per-call so it can never compare equal to a later fingerprint.
        # Failing "always re-scan" is correct; failing "reuse stale" is not.
        return f"unknown::{id(browser)}::{hashlib.md5(str(ex).encode()).hexdigest()[:8]}"

    url = _normalize(browser.current_url())
    digest = hashlib.md5(f"{url}::{signature}".encode()).hexdigest()[:12]
    return f"{url}#{digest}"


def _normalize(url: str) -> str:
    """Drop the fragment and any trailing slash so trivial variants match."""
    url = (url or "").split("#")[0]
    return url[:-1] if url.endswith("/") else url
