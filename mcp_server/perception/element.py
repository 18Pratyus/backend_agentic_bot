"""
The one noun the whole server speaks: a perceived UI element.

No logic here beyond classification — this is the shared vocabulary between the
perception layer (which produces Elements) and the tools layer (which acts on them).
"""

from dataclasses import dataclass, field
from enum import Enum


class ElemKind(str, Enum):
    """What an element really IS — decided by the DOM, never by how it looks.

    This distinction is the guardrail that stops the agent typing a password into
    a decorative icon that merely happened to look like a text field to the detector.

    SELECT and CHECKBOX are separated out from BUTTON because they cannot be driven
    by clicking a coordinate: a native <select> opens an OS-drawn menu that is not
    part of the page and cannot be screenshotted, and a checkbox needs to be SET to
    a state rather than blindly toggled.
    """
    INPUT = "INPUT"        # typeable field
    SELECT = "SELECT"      # native <select> dropdown — use select_option
    CHECKBOX = "CHECKBOX"  # checkbox or radio — use set_checkbox
    LINK = "LINK"          # <a href> navigation
    BUTTON = "BUTTON"      # button / role=button / submit
    OTHER = "OTHER"        # text, image, non-interactive


@dataclass
class Element:
    """One interactive element on the page.

    Identity comes from the DOM (`id` is the data-aid stamped by dom_inventory), so
    it survives scrolling and re-perceiving. The *label* comes from vision (OCR),
    because that is what a human actually reads on screen — a button whose DOM text
    is empty but which visibly says "Sign in" is still "Sign in" to the user.
    """
    id: int                                   # = DOM data-aid, stable across scrolls
    text: str = ""                            # best label seen (OCR, falling back to DOM)
    dom: dict = field(default_factory=dict)   # {tag,type,name,href,value,editable,clickable,...}
    page_rect: tuple = (0, 0, 0, 0)           # x,y,w,h in PAGE coords (survives scrolling)

    # True only when OCR actually read a label off this element during the scan.
    # NOTE: False does NOT mean "off screen" — the detector regularly skips a
    # control that is plainly visible (thin borders, low contrast, an empty field
    # with no text in it yet). It means only "this label came from the DOM, not
    # from pixels". Reporting it as below-the-fold would send the agent scrolling
    # for something already in front of it.
    seen_by_vision: bool = False

    @property
    def kind(self) -> ElemKind:
        d = self.dom or {}
        tag = (d.get("tag") or "").upper()
        input_type = (d.get("type") or "").lower()

        # Order matters: these two are checked before `editable`/`clickable`,
        # because the inventory marks them clickable and they would otherwise be
        # reported as plain BUTTONs and driven by a coordinate click.
        if tag == "SELECT":
            return ElemKind.SELECT
        if tag == "INPUT" and input_type in ("checkbox", "radio"):
            return ElemKind.CHECKBOX

        if d.get("editable"):
            return ElemKind.INPUT
        if tag == "A":
            return ElemKind.LINK
        if d.get("clickable"):
            return ElemKind.BUTTON
        return ElemKind.OTHER

    @property
    def value(self) -> str:
        """Current live value of an input (already masked for password fields)."""
        return (self.dom or {}).get("value", "")

    @property
    def kind_phrase(self) -> str:
        """The kind with the right article, for readable error messages."""
        kind = self.kind.value
        article = "an" if kind[0] in "AEIOU" else "a"
        return f"{article} {kind}"

    @property
    def options(self) -> list:
        """Choices for a <select>, as [{'label': ..., 'value': ...}, ...]."""
        return (self.dom or {}).get("options") or []

    @property
    def is_checked(self) -> bool:
        """Current state of a checkbox/radio."""
        return bool((self.dom or {}).get("checked"))

    def describe(self) -> str:
        """One compact line for the agent to read. It acts BY id, so the id leads."""
        parts = [f"#{self.id}", f"[{self.kind.value}]", f"label={self.text[:40]!r}"]

        if self.kind is ElemKind.INPUT:
            # Never echo a real password back to the model or into a chat transcript.
            shown = "•" * len(self.value) if self.dom.get("type") == "password" else self.value
            if self.dom.get("name"):
                parts.append(f"name={self.dom['name']!r}")
            parts.append(f"value={shown!r}")

        elif self.kind is ElemKind.SELECT:
            if self.dom.get("name"):
                parts.append(f"name={self.dom['name']!r}")
            parts.append(f"selected={self.dom.get('selected') or ''!r}")
            # The choices must be listed here: they live in an OS-drawn menu that
            # never appears in a screenshot, so this is the agent's only way to
            # learn what it is allowed to pick.
            labels = [o.get("label", "") for o in self.options if o.get("label")]
            if labels:
                shown_labels = labels[:12]
                more = f" +{len(labels) - 12} more" if len(labels) > 12 else ""
                parts.append(f"options={shown_labels}{more}")

        elif self.kind is ElemKind.CHECKBOX:
            if self.dom.get("name"):
                parts.append(f"name={self.dom['name']!r}")
            parts.append(f"type={self.dom.get('type', '')}")
            parts.append("checked" if self.is_checked else "unchecked")

        elif self.kind is ElemKind.LINK and self.dom.get("href"):
            parts.append(f"href={self.dom['href'][:50]!r}")

        if not self.seen_by_vision:
            # Label source, NOT a position claim — see seen_by_vision above.
            parts.append("(dom-label)")
        return " ".join(parts)
