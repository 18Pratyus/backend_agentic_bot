"""Tool: close the browser and end the session."""

from browser.browser_session import close_session, has_session


def close_browser() -> str:
    """Close the browser window and end the browsing session.

    Call this when the task is finished. Everything is discarded, including any
    logged-in session, so only close when you are genuinely done — the next
    open_url starts from a clean browser with no cookies.

    Returns:
        Confirmation.
    """
    if not has_session():
        return "No browser was open."
    close_session()
    return "Browser closed. Any logged-in session has ended."
