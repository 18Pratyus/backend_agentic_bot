"""Tool: choose an option in a dropdown."""

from browser.browser_session import get_session, ElementNotPerceived
from perception.element import ElemKind


def select_option(element_id: int, option: str) -> str:
    """Choose an option in a dropdown, by the option's visible text.

    Use this for elements listed as [SELECT] — observe_page shows their available
    options. Do not try to click a dropdown open and then click an option: a
    native dropdown menu is drawn by the operating system, not the page, so it
    cannot be seen or clicked that way.

    Args:
        element_id: The number shown for the dropdown by observe_page.
        option: The visible text of the option to choose, exactly as listed.

    Returns:
        Confirmation, including what the dropdown shows afterwards.
    """
    session = get_session()
    try:
        element = session.find(element_id)
    except ElementNotPerceived as ex:
        return f"Cannot select: {ex}"

    if element.kind is not ElemKind.SELECT:
        hint = {
            ElemKind.INPUT: " Use type_into_element instead.",
            ElemKind.CHECKBOX: " Use set_checkbox instead.",
            ElemKind.BUTTON: " Use click_element instead.",
            ElemKind.LINK: " Use click_element instead.",
        }.get(element.kind, "")
        return (f"Cannot use select_option on #{element_id} ({element.text!r}): "
                f"it is {element.kind_phrase}, not a dropdown.{hint}")

    # Check the option exists before trying, so the agent gets the real list back
    # rather than a Playwright timeout it cannot interpret.
    labels = [o.get("label", "") for o in element.options]
    if option not in labels:
        close = [l for l in labels if option.lower() in l.lower()]
        hint = f" Did you mean {close[0]!r}?" if close else ""
        return (f"No option {option!r} in #{element_id}. "
                f"Available options: {labels}.{hint}")

    try:
        session.browser.select_option(element_id, option)
    except Exception as ex:
        return f"Could not select {option!r} in #{element_id}: {ex}"

    session.refresh_values()
    return (f"Selected {option!r} in #{element_id} ({element.text!r}). "
            f"Now showing: {element.dom.get('selected') or option!r}")
