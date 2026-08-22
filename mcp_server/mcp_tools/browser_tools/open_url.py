"""Tool: open a URL in the browser."""

from browser.browser_session import get_session


def open_url(url: str) -> str:
    """Open a web page in the browser and wait until it has finished loading.

    Starts the browser on first use, and reuses the same window (and its cookies
    and login session) for every later call.

    Args:
        url: Address to open. "https://" is added if you omit the scheme.

    Returns:
        The final URL and page title. Redirects mean this can differ from `url`.
        Call observe_page next to see what is on the page.
    """
    session = get_session()
    final_url = session.browser.navigate(url)

    # Element ids belong to the page that was perceived; a new document
    # invalidates them. Clear so a stale "#7" cannot silently target the wrong thing.
    session.invalidate()

    return (f"Opened: {final_url}\n"
            f"Title: {session.browser.title()}\n"
            "Call observe_page to see the elements on this page.")
