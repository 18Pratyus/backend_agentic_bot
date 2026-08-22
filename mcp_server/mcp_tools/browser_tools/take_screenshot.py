"""Tool: capture the page as an image — the visual proof an action worked."""

from datetime import datetime

import settings
from browser.browser_session import get_session

# The host-app looks for this prefix in the tool's reply to learn which file was
# written, so it can serve that image into the chat. Changing this string means
# changing business_logic/mcp/extract_screenshot.py to match.
SAVED_PREFIX = "SCREENSHOT_SAVED:"


def take_screenshot(full_page: bool = False) -> str:
    """Capture the current page as an image.

    This is how you show the user proof — that a login succeeded, that a form was
    submitted, that the expected screen is on screen. The image is saved and shown
    to the user automatically, so you do not need to describe it or link to it.

    Args:
        full_page: False (default) captures what is currently visible. True
            captures the entire scrollable page, which is better as evidence of a
            long page but produces a much taller image.

    Returns:
        Confirmation naming the saved file.
    """
    session = get_session()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    filename = f"proof-{stamp}.png"
    path = settings.SHOTS_DIR / filename

    if full_page:
        session.browser.screenshot_full_page(path)
    else:
        session.browser.screenshot(path)

    # Returning the FILENAME as text rather than the image bytes is deliberate.
    # A base64 image would be re-sent to the model on every subsequent turn,
    # costing a fortune in tokens and teaching it nothing it cannot already see
    # by calling observe_page. The user gets the picture; the model gets the name.
    return (f"{SAVED_PREFIX}{filename}\n"
            f"Screenshot captured of {session.browser.current_url()} "
            "and shown to the user.")
