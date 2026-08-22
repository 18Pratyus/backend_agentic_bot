"""Tool: look at the current page and list everything on it that can be used."""

from browser.browser_session import get_session


def observe_page() -> str:
    """Look at the current page and list every element you can interact with.

    Scrolls through the whole page, detects each control visually, reads its
    label, and confirms against the DOM what it really is. Every element gets a
    number — use that number with click_element and type_into_element.

    Call this after opening a page, and again after any action that changes the
    page (a click that navigates, a form that submits). Element numbers are only
    valid for the page they were read from.

    Returns:
        The URL, the title, and a numbered list of elements. Each line shows the
        id, the kind (INPUT / LINK / BUTTON / OTHER), the visible label, and the
        current value for input fields. Items marked "(dom-label)" are perfectly
        usable — the marker only means the label came from the page's markup
        rather than being read off the screen.
    """
    session = get_session()
    session.observe()
    if not session.elements:
        return ("No interactive elements found on this page. It may still be "
                "loading, or the content may be inside an iframe.")
    return session.describe()
