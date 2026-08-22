"""Tool: report where the browser currently is."""

from browser.browser_session import get_session, has_session


def get_page_info() -> str:
    """Report the current URL and page title, without re-scanning the page.

    Cheap compared to observe_page. Use it to confirm where you ended up after a
    click, or to check whether a login redirected you somewhere new.

    Returns:
        The current URL and title, plus whether the page has been observed yet.
    """
    if not has_session():
        return "No browser is open. Use open_url to start."

    session = get_session()
    observed = (f"{len(session.elements)} elements currently known"
                if session.elements
                else "not observed yet — call observe_page")

    return (f"URL: {session.browser.current_url()}\n"
            f"Title: {session.browser.title()}\n"
            f"Elements: {observed}")
