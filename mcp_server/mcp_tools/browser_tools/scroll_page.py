"""Tool: scroll the page."""

from browser.browser_session import get_session


def scroll_page(direction: str = "down", amount: int = 1) -> str:
    """Scroll the page up or down by whole screens.

    You rarely need this for finding elements — observe_page already scans the
    entire page including what is below the fold. Use it when you want to bring a
    particular part of the page on screen, for example before taking a screenshot
    as proof.

    Args:
        direction: "down", "up", or "top" to jump back to the very top.
        amount: How many screen-heights to scroll. Ignored for "top".

    Returns:
        The scroll position afterwards.
    """
    session = get_session()
    browser = session.browser

    direction = direction.lower().strip()
    if direction == "top":
        browser.scroll_to_top()
        return "Scrolled to the top of the page."

    if direction not in ("up", "down"):
        return f"Unknown direction {direction!r}. Use 'down', 'up', or 'top'."

    if amount < 1:
        return f"Amount must be at least 1, got {amount}."

    step = browser.viewport_height() * amount
    browser.scroll_by(-step if direction == "up" else step)

    position = browser.scroll_y()
    total = max(browser.page_height() - browser.viewport_height(), 1)
    return (f"Scrolled {direction} {amount} screen(s). "
            f"Now at {position}px of {total}px ({100 * position // total}% down).")
