"""Tool: go back to the previous page."""

from browser.browser_session import get_session, has_session


def go_back() -> str:
    """Go back to the previous page, like the browser's back button.

    Useful after following a link that turned out to be wrong.

    Returns:
        The URL you land on. Element ids from the page you left are no longer
        valid — call observe_page again.
    """
    if not has_session():
        return "No browser is open. Use open_url to start."

    session = get_session()
    try:
        url = session.browser.go_back()
    except Exception as ex:
        return f"Could not go back: {ex}. There may be no previous page."

    session.invalidate()
    return f"Went back to: {url}\nCall observe_page to see this page's elements."
