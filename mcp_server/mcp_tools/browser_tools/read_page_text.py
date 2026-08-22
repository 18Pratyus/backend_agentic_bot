"""Tool: read the text content of the page."""

from browser.browser_session import get_session, has_session

# Enough to cover a confirmation banner, an error message or a results list,
# without returning an entire article and swamping the conversation.
DEFAULT_LIMIT = 3000
MAX_LIMIT = 20000


def read_page_text(contains: str = "", limit: int = DEFAULT_LIMIT) -> str:
    """Read the visible text on the page.

    observe_page tells you what you can CLICK; this tells you what the page
    SAYS. Use it to confirm an outcome — a "Welcome back" greeting after a
    login, an "Invalid credentials" error, an order number, a search result
    count. Only text a human could actually see is returned; hidden markup is not.

    Args:
        contains: If given, return only the lines containing this text
            (case-insensitive). Use it to check for a specific message rather
            than reading the whole page.
        limit: Maximum characters to return (default 3000, max 20000).

    Returns:
        The page text, or the matching lines when `contains` is given.
    """
    if not has_session():
        return "No browser is open. Use open_url to start."

    session = get_session()
    text = session.browser.visible_text().strip()
    if not text:
        return "The page has no readable text."

    limit = max(1, min(int(limit), MAX_LIMIT))

    if contains:
        needle = contains.lower()
        matches = [ln.strip() for ln in text.splitlines() if needle in ln.lower()]
        if not matches:
            return (f"No line containing {contains!r} was found on this page. "
                    "The text may be worded differently — read the page without "
                    "`contains` to see what it actually says.")
        joined = "\n".join(matches)
        return (f"{len(matches)} line(s) containing {contains!r}:\n{joined[:limit]}")

    if len(text) > limit:
        return (f"{text[:limit]}\n\n"
                f"[truncated — {len(text) - limit} more characters. "
                "Use `contains` to search for something specific.]")
    return text
