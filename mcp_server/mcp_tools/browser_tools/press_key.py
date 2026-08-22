"""Tool: press a single keyboard key."""

from browser.browser_session import get_session

# Guard against the agent inventing key names. Playwright silently accepts an
# unknown key and does nothing, which looks like "the site ignored it" and sends
# the agent debugging the wrong thing.
ALLOWED_KEYS = {
    "Enter", "Tab", "Escape", "Backspace", "Delete",
    "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
    "Home", "End", "PageUp", "PageDown", "Space",
}


def press_key(key: str) -> str:
    """Press a single key, such as Enter to submit a focused form.

    Applies to whatever currently has focus — normally the field you last typed
    into.

    Args:
        key: One of Enter, Tab, Escape, Backspace, Delete, ArrowUp, ArrowDown,
            ArrowLeft, ArrowRight, Home, End, PageUp, PageDown, Space.

    Returns:
        Confirmation and the URL afterwards, so you can tell whether it navigated.
    """
    if key not in ALLOWED_KEYS:
        return (f"Unsupported key {key!r}. Supported keys: "
                f"{', '.join(sorted(ALLOWED_KEYS))}.")

    session = get_session()
    url_before = session.browser.current_url()
    session.browser.press_key(key)
    url_after = session.browser.current_url()

    if url_after != url_before:
        session.invalidate()
        return (f"Pressed {key}. The page navigated:\n"
                f"  from {url_before}\n  to   {url_after}\n"
                "Call observe_page to see the new page.")
    return f"Pressed {key}. Still on {url_after}."
