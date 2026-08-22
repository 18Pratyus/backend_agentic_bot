"""Tool: type text into an input field."""

from browser.browser_session import get_session, ElementNotPerceived
from perception.element import ElemKind


def type_into_element(element_id: int, text: str) -> str:
    """Type text into an input field, replacing whatever is already in it.

    Focuses the field first, clears it, then types. Use this for usernames,
    passwords, search boxes and any other text field.

    Args:
        element_id: The number shown for the field by observe_page.
        text: The text to enter.

    Returns:
        Confirmation, including what the field contains afterwards so you can
        verify it landed. Password fields are reported masked.
    """
    session = get_session()
    try:
        element = session.find(element_id)
    except ElementNotPerceived as ex:
        return f"Cannot type: {ex}"

    # Refuse rather than type into the wrong thing. The DOM already told us what
    # this element is, so a button here means the agent picked the wrong id —
    # typing anyway would send keystrokes to the page and look like it worked.
    if element.kind is not ElemKind.INPUT:
        hint = {
            ElemKind.SELECT: " Use select_option instead.",
            ElemKind.CHECKBOX: " Use set_checkbox instead.",
            ElemKind.BUTTON: " Use click_element instead.",
            ElemKind.LINK: " Use click_element instead.",
        }.get(element.kind, " Pick an element listed as [INPUT].")
        return (f"Cannot type into #{element_id} ({element.text!r}): "
                f"it is {element.kind_phrase}, not a text field.{hint}")

    point = session.click_point_for(element)
    if point is None:
        return (f"Cannot type into #{element_id}: it is no longer on the page. "
                "Call observe_page to refresh.")

    session.browser.click_xy(*point)          # focus it
    session.browser.clear_and_type(text)
    session.refresh_values()                  # read back what actually landed

    is_password = element.dom.get("type") == "password"
    shown = "•" * len(element.value) if is_password else repr(element.value)
    return f"Typed into #{element_id} ({element.text!r}). Field now contains: {shown}"
