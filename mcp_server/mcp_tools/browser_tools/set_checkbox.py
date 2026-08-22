"""Tool: tick or untick a checkbox / choose a radio button."""

from browser.browser_session import get_session, ElementNotPerceived
from perception.element import ElemKind


def set_checkbox(element_id: int, checked: bool = True) -> str:
    """Tick or untick a checkbox, or choose a radio button.

    Sets the element to the state you ask for. Safe to call more than once —
    asking for checked when it is already checked leaves it checked, unlike
    clicking it, which would turn it back off.

    Args:
        element_id: The number shown for the checkbox or radio by observe_page.
        checked: True to tick it (default), False to untick it.

    Returns:
        Confirmation of the resulting state.
    """
    session = get_session()
    try:
        element = session.find(element_id)
    except ElementNotPerceived as ex:
        return f"Cannot set: {ex}"

    if element.kind is not ElemKind.CHECKBOX:
        hint = {
            ElemKind.INPUT: " Use type_into_element instead.",
            ElemKind.SELECT: " Use select_option instead.",
            ElemKind.BUTTON: " Use click_element instead.",
            ElemKind.LINK: " Use click_element instead.",
        }.get(element.kind, "")
        return (f"Cannot use set_checkbox on #{element_id} ({element.text!r}): "
                f"it is {element.kind_phrase}, not a checkbox or radio button.{hint}")

    is_radio = element.dom.get("type") == "radio"
    if is_radio and not checked:
        # A radio button cannot be turned off directly — it only clears when a
        # sibling in its group is chosen. Saying so is more useful than a
        # Playwright error the agent cannot act on.
        return (f"Cannot untick radio button #{element_id}. Radio buttons are "
                "cleared by selecting a different option in the same group.")

    if element.is_checked == checked:
        state = "checked" if checked else "unchecked"
        return f"#{element_id} ({element.text!r}) was already {state}. Nothing to do."

    try:
        session.browser.set_checkbox(element_id, checked)
    except Exception as ex:
        return f"Could not change #{element_id}: {ex}"

    session.refresh_values()
    state = "checked" if element.is_checked else "unchecked"
    return f"#{element_id} ({element.text!r}) is now {state}."
