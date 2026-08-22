"""
COMBINE — turn the current page into a clean list of Element objects.

How the two halves fit together:

  DOM    gives the COMPLETE inventory of every interactive element, including the
         ones below the fold that vision will never see. Scroll-proof.
  VISION scrolls the whole page in viewport-sized steps, detects boxes, reads their
         text, and maps each box back to a DOM node via data-aid.

Dedup is by DOM NODE, not by coordinate. That is the important part: the same
button seen in two overlapping viewport passes resolves to one data-aid and is
counted once, with no coordinate-matching fuzziness to get wrong.

A short page is ONE pass with no scrolling; a long page is N passes. Same loop.

To ACT on an element, `locate_for_action` scrolls it into view, re-perceives just
the current viewport, and returns a LIVE click point. Coordinates captured during
the scan are never reused for clicking — the page may have moved since.
"""

import numpy as np
from PIL import ImageDraw

import settings
from logger import get_logger
from perception.element import Element
from perception.box_detector import detect_boxes
from perception.text_reader import read_text
from perception.dom_mapper import map_points
from perception import dom_inventory

log = get_logger("perceiver")

# Vision-only elements get data-aids starting high so they can never collide with
# the inventory's own 1..N numbering.
_VISION_ONLY_AID_BASE = 90000


def _perceive_viewport(browser, annotate=False, read_labels=True):
    """Run vision on the CURRENT viewport. Returns (boxes, centers, texts).

    `read_labels=False` skips OCR entirely and returns empty strings. Detection
    gives us WHERE things are; OCR only gives us what they SAY. When the caller
    just needs a coordinate — locating a known element to click it — reading text
    off every box on the screen is pure waste, and OCR is the expensive half.
    """
    img = browser.screenshot(settings.LIVE_SHOT)
    boxes = detect_boxes(img)

    centers = [((x1 + x2) // 2, (y1 + y2) // 2) for (x1, y1, x2, y2, _c) in boxes]

    if read_labels:
        arr = np.array(img.convert("RGB"))
        texts = [read_text(arr[y1:y2, x1:x2]) for (x1, y1, x2, y2, _c) in boxes]
    else:
        texts = [""] * len(boxes)

    if annotate:
        _draw_boxes(img.copy(), boxes, settings.ANNOTATED_SHOT)
    return boxes, centers, texts


def perceive_page(browser, annotate=True):
    """Build the page's element list: DOM inventory enriched by a full-page vision pass."""
    inv = dom_inventory.build_inventory(browser)
    if not inv:
        # Almost always means we looked mid-navigation. Settle and retry once.
        log.info("inventory empty -> waiting for the page to settle, retrying")
        browser.wait(800)
        inv = dom_inventory.build_inventory(browser)

    browser.scroll_to_top()
    viewport_h = browser.viewport_height()

    seen_text = {}                              # aid -> best OCR text
    inv_aids = {e["aid"] for e in inv}
    extra = {}                                  # aid -> facts for vision-only controls
    # Start above anything already stamped on the page, not at a fixed number —
    # otherwise a control discovered on a later scan collides with one stamped on
    # an earlier scan. See dom_inventory.next_free_aid.
    next_vision_aid = dom_inventory.next_free_aid(browser, _VISION_ONLY_AID_BASE)

    for _ in range(settings.MAX_VIEWPORTS):
        _boxes, centers, texts = _perceive_viewport(browser, annotate)
        doms = map_points(browser, centers)

        # (a) Enrich inventoried elements with the label vision actually read.
        for dom, text in zip(doms, texts):
            aid = dom.get("aid") if dom else None
            if aid in inv_aids and text and aid not in seen_text:
                seen_text[aid] = text

        # (b) Reconcile: boxes matching NO inventoried element are JS-wired controls
        #     the DOM rules cannot see. Promote them to real clickable elements.
        missed = [i for i, dom in enumerate(doms)
                  if not (dom and dom.get("aid") in inv_aids)]
        if missed:
            facts = dom_inventory.register_points(
                browser, [centers[i] for i in missed], next_vision_aid)
            for i, fact in zip(missed, facts):
                if not fact:
                    continue
                aid = fact["aid"]
                if aid in inv_aids:              # walk-up landed on a known element
                    if texts[i] and aid not in seen_text:
                        seen_text[aid] = texts[i]
                    continue
                if not fact.get("existing"):
                    next_vision_aid += 1         # we consumed this id
                extra.setdefault(aid, fact)
                if texts[i] and not extra[aid].get("text"):
                    extra[aid]["text"] = texts[i]

        # Advance one viewport, or stop if we are at the bottom / cannot move.
        before = browser.scroll_y()
        if before + viewport_h >= browser.page_height() - 5:
            break
        browser.scroll_by(viewport_h)
        if browser.scroll_y() <= before:
            break

    browser.scroll_to_top()

    elements = [
        Element(
            id=e["aid"],
            text=seen_text.get(e["aid"]) or e.get("text") or e.get("name") or "",
            dom={k: e.get(k) for k in
                 ("tag", "type", "name", "href", "value", "editable", "clickable",
                  "icon", "title", "options", "selected", "checked")},
            page_rect=(e["px"], e["py"], e["w"], e["h"]),
            seen_by_vision=e["aid"] in seen_text,
        )
        for e in inv if e.get("visible")
    ]

    # Append vision-only discoveries. Require a label/href/name so we do not turn
    # decorative boxes (logos, dividers) into things the agent thinks it can click.
    vision_only = 0
    for aid, fact in extra.items():
        if not (fact.get("text") or fact.get("href") or fact.get("name")):
            continue
        elements.append(Element(
            id=aid,
            text=fact.get("text") or fact.get("name") or "",
            dom={"tag": fact.get("tag", ""), "type": fact.get("type", ""),
                 "name": fact.get("name", ""), "href": fact.get("href", ""),
                 "value": fact.get("value", ""), "editable": False, "clickable": True,
                 "icon": "", "title": fact.get("title", "")},
            page_rect=(fact.get("px", 0), fact.get("py", 0), fact.get("w", 0), fact.get("h", 0)),
            seen_by_vision=True,
        ))
        vision_only += 1

    log.info("perceived %d elements (%d labelled by vision, %d vision-only)",
             len(elements), len(seen_text), vision_only)
    return elements


def refresh_values(browser, elements):
    """Cheaply re-read live element state — no scrolling, no vision.

    Used after typing/selecting so the caller can confirm what actually landed.
    """
    if not elements:
        return elements
    states = dom_inventory.read_live_state(browser, [e.id for e in elements])
    for element, state in zip(elements, states):
        if not state:
            continue
        element.dom["value"] = state.get("value", element.dom.get("value", ""))
        if "checked" in state:
            element.dom["checked"] = state["checked"]
        if "selected" in state:
            element.dom["selected"] = state["selected"]
    return elements


def light_refresh(browser, elements):
    """Refresh an UNCHANGED page without paying for a full re-scan.

    Re-reads live state for the whole page, then re-runs vision on the CURRENT
    viewport only — no scrolling through every screen, which is where nearly all
    the cost of perceive_page() goes.

    Only valid when the page's structural fingerprint is unchanged, i.e. the same
    controls still exist. The caller (BrowserSession) owns that decision.
    """
    refresh_values(browser, elements)

    by_aid = {e.id: e for e in elements}
    _boxes, centers, texts = _perceive_viewport(browser, annotate=True)
    for text, dom in zip(texts, map_points(browser, centers)):
        aid = dom.get("aid") if dom else None
        if aid in by_aid and text:
            by_aid[aid].text = text
            by_aid[aid].seen_by_vision = True

    log.info("light refresh: %d elements, viewport re-read only", len(elements))
    return elements


def locate_for_action(browser, element: Element):
    """Scroll `element` into view and return its CURRENT on-screen click point.

    Vision first: re-detect boxes right now and use the one that maps to this
    element's data-aid. The DOM rect is only a fallback. Re-perceiving at action
    time is what makes this robust on dynamic pages — the element may have moved,
    re-rendered, or been repainted since the scan, and a stale coordinate would
    click whatever slid into its place.
    """
    dom_inventory.scroll_into_view(browser, element.id)

    # Full vision pass, OCR included. Matching below is by data-aid, so the text
    # is not strictly required for the common case — but it is what makes the
    # label fallback beneath it possible, and correctness on a re-rendered page
    # matters more here than the second or two OCR costs.
    _boxes, centers, texts = _perceive_viewport(browser, annotate=False)
    doms = map_points(browser, centers)

    for center, dom in zip(centers, doms):
        if dom and dom.get("aid") == element.id:
            return center

    # FALLBACK: the id did not match anything on screen, which happens when the
    # page re-rendered and handed out fresh data-aids. The control itself is
    # usually still there, still saying the same thing — so match on the label
    # vision just read. This is exactly the case selectors fail on.
    label = (element.text or "").strip().lower()
    if label:
        for center, text, dom in zip(centers, texts, doms):
            if not text:
                continue
            if text.strip().lower() == label:
                log.info("element #%s not found by id; matched by label %r instead",
                         element.id, element.text)
                return center

    rect = dom_inventory.viewport_center(browser, element.id)
    return tuple(rect) if rect else None


def describe_elements(browser, elements) -> str:
    """The compact text the agent reads. It acts BY id."""
    lines = [e.describe() for e in elements]
    return (f"URL: {browser.current_url()}\n"
            f"TITLE: {browser.title()}\n"
            f"ELEMENTS ({len(elements)}) — act by id:\n  " + "\n  ".join(lines))


def _draw_boxes(img, boxes, path):
    """Save the annotated frame — the visual proof of what was detected."""
    draw = ImageDraw.Draw(img)
    for i, (x1, y1, x2, y2, _conf) in enumerate(boxes, 1):
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1 + 3, y1 + 3), str(i), fill="red")
    img.save(path)
