"""Tool: click one of the elements listed by observe_page."""

from browser.browser_session import get_session, ElementNotPerceived


def click_element(element_id: int) -> str:
    """Click an element by its id from observe_page.

    The element is scrolled into view and re-detected immediately before the
    click, so it still works when the page has shifted or re-rendered since you
    last observed it.

    Args:
        element_id: The number shown for the element by observe_page.

    Returns:
        What was clicked, and the URL afterwards. If the URL changed, the click
        navigated — call observe_page again before acting further.
    """
    session = get_session()
    try:
        element = session.find(element_id)
    except ElementNotPerceived as ex:
        return f"Cannot click: {ex}"

    point = session.click_point_for(element)
    if point is None:
        return (f"Cannot click #{element_id} ({element.text!r}): it is no longer on "
                "the page. Call observe_page to get the current elements.")

    url_before = session.browser.current_url()
    session.browser.click_xy(*point)
    url_after = session.browser.current_url()

    label = element.text or element.dom.get("name") or element.kind.value
    if url_after != url_before:
        session.invalidate()        # ids belong to the old page
        return (f"Clicked #{element_id} ({label!r}). The page navigated:\n"
                f"  from {url_before}\n  to   {url_after}\n"
                "Call observe_page to see the new page.")

    return (f"Clicked #{element_id} ({label!r}). Still on {url_after}. "
            "The page may have changed in place — call observe_page to check.")
