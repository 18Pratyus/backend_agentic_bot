"""
DOM INVENTORY — the complete, scroll-proof list of every interactive element on
the WHOLE page, and the thing that gives each one a stable identity.

Division of labour with the vision layer:
    DOM    = inventory + identity   (what exists, and what to call it)
    VISION = perception + clicking  (what is on screen, and where to click it)

Vision alone cannot tell a real <input> from a div that looks like one; the DOM
cannot see a control that only exists after JS paints it. Each covers the other's
blind spot, and `data-aid` is the key that joins them.
"""

import settings
from logger import get_logger

log = get_logger("dom_inventory")

# Stamp every interactive element with a stable data-aid and return its facts,
# including PAGE coordinates so it can be scrolled back into view later.
#
# Deliberately framework-agnostic: native HTML, ARIA roles, custom web components
# (oxd-*/mat-*/ion-*) and clickable containers (div/span/li with cursor:pointer).
# Restricting this to <a>/<button> would miss most of a React/Angular/Vue app.
_INVENTORY_JS = """() => {
  const TEXTY = ['','text','email','password','search','tel','url','number'];
  const NATIVE = new Set(['A','BUTTON','INPUT','TEXTAREA','SELECT','SUMMARY']);
  const ROLES  = new Set(['button','link','menuitem','menuitemcheckbox','menuitemradio','tab',
    'checkbox','radio','switch','option','combobox','textbox','searchbox','slider','treeitem','gridcell','spinbutton']);
  const NATIVE_SEL = 'a,button,input,textarea,select,summary,[role=button],[role=link],[role=menuitem],'
    + '[role=tab],[role=checkbox],[role=radio],[role=option],[role=combobox],[role=switch]';

  const role = (el) => (el.getAttribute('role') || '').toLowerCase();
  const pointer = (el) => { try { return getComputedStyle(el).cursor === 'pointer'; } catch(e) { return false; } };
  const isNative = (el) => NATIVE.has(el.tagName) || ROLES.has(role(el));
  const isCustom = (el) => el.tagName.includes('-');

  const candidate = (el) => {
    if (isNative(el)) return true;
    if (el.hasAttribute('onclick') || el.hasAttribute('aria-haspopup') || el.hasAttribute('aria-expanded')
        || el.getAttribute('contenteditable') === 'true' || el.getAttribute('draggable') === 'true') return true;
    const ti = el.getAttribute('tabindex');
    if (ti !== null && ti !== '-1') return true;
    if (isCustom(el) && pointer(el)) return true;
    if (['DIV','SPAN','LI','I','SVG','IMG','P','TD'].includes(el.tagName) && pointer(el)) return true;
    return false;
  };

  let cands = Array.from(document.querySelectorAll('body *')).slice(0, 5000).filter(candidate);
  const candSet = new Set(cands);
  // Keep the OUTERMOST meaningful control. Without this a single button reports as
  // three overlapping elements (li > span > i), and the agent clicks the icon glyph
  // instead of the control that carries the handler.
  cands = cands.filter(el => {
    if (isNative(el)) return true;
    if (el.querySelector(NATIVE_SEL)) return false;
    let p = el.parentElement;
    while (p) { if (candSet.has(p) && !isNative(p) && !p.querySelector(NATIVE_SEL)) return false; p = p.parentElement; }
    return true;
  });

  // Icon-only buttons (edit/delete/help) carry their meaning in a class name.
  const iconName = (el) => {
    const ic = (el.matches && el.matches('i,svg')) ? el : (el.querySelector ? el.querySelector('i,svg,[class*=icon]') : null);
    if (!ic) return '';
    const m = (ic.getAttribute('class') || '').match(/\\b(?:bi|fa|fas|far|fal|mdi|glyphicon|oxd-icon|icon)-([a-z0-9-]+)/i);
    return m ? m[1].replace(/-(fill|lg|sm|outline|o|line)$/, '').replace(/-/g, ' ').trim() : '';
  };
  const assocLabel = (el) => {
    try { if (el.id) { const l = document.querySelector('label[for="' + CSS.escape(el.id) + '"]'); if (l) return (l.innerText || '').trim(); } } catch(e) {}
    const wl = el.closest && el.closest('label'); if (wl) return (wl.innerText || '').trim();
    const lb = el.getAttribute('aria-labelledby'); if (lb) { const t = document.getElementById(lb); if (t) return (t.innerText || '').trim(); }
    return '';
  };
  // Best-available label, most meaningful source first.
  const labelOf = (el, icon) => {
    for (const c of [(el.innerText || '').trim(), el.getAttribute('aria-label') || '', assocLabel(el),
                     el.getAttribute('title') || '', el.getAttribute('placeholder') || '',
                     el.getAttribute('alt') || '', (el.value !== undefined ? String(el.value) : ''), icon]) {
      if (c) return c;
    }
    const s = el.querySelector && el.querySelector('svg title'); return s ? (s.textContent || '').trim() : '';
  };

  const out = [];
  cands.forEach((el, i) => {
    const aid = i + 1;
    el.setAttribute('data-aid', String(aid));
    const r = el.getBoundingClientRect();
    let st; try { st = getComputedStyle(el); } catch(e) { st = {}; }
    const visible = st.display !== 'none' && st.visibility !== 'hidden' && r.width > 1 && r.height > 1;
    const tag = el.tagName;
    const itype = (el.getAttribute('type') || '').toLowerCase();
    const icon = iconName(el);
    const editable = (tag === 'INPUT' && TEXTY.includes(itype)) || tag === 'TEXTAREA' || el.isContentEditable === true
                     || ['textbox', 'searchbox'].includes(role(el));

    const facts = {
      aid, tag, type: itype,
      name: el.getAttribute('name') || el.getAttribute('placeholder') || el.getAttribute('aria-label') || assocLabel(el) || '',
      href: el.getAttribute('href') || '',
      value: (el.value !== undefined ? String(el.value) : ''),
      title: el.getAttribute('title') || '',
      icon: icon,
      text: (labelOf(el, icon) || '').slice(0, 60),
      editable, clickable: !editable, visible,
      px: Math.round(r.left + window.scrollX),      // PAGE coords, not viewport
      py: Math.round(r.top + window.scrollY),
      w: Math.round(r.width), h: Math.round(r.height)
    };

    // A native <select> opens an OS-drawn menu that no screenshot can capture, so
    // its choices have to be read from the DOM here or they are invisible to the
    // agent entirely.
    if (tag === 'SELECT') {
      facts.options = Array.from(el.options).slice(0, 50).map(o => ({
        label: (o.textContent || '').trim(), value: o.value }));
      const sel = el.options[el.selectedIndex];
      facts.selected = sel ? (sel.textContent || '').trim() : '';
    }

    // For a checkbox/radio the meaningful state is checked/unchecked — `value` is
    // usually the useless string 'on'.
    if (itype === 'checkbox' || itype === 'radio') {
      facts.checked = !!el.checked;
    }

    out.push(facts);
  });
  return out;
}"""


def build_inventory(browser) -> list:
    """Stamp data-aid on every interactive element and return the master list."""
    inv = browser.evaluate(_INVENTORY_JS) or []
    log.info("DOM inventory: %d interactive elements", len(inv))
    return inv


def scroll_into_view(browser, aid):
    """Centre an element on screen so vision can look at it before we click."""
    browser.evaluate(
        "(a) => { const el = document.querySelector('[data-aid=\"'+a+'\"]'); "
        "if (el) el.scrollIntoView({block:'center', inline:'center'}); }", aid)
    browser.wait(settings.SCROLL_SETTLE_MS)


def viewport_center(browser, aid):
    """Current on-screen centre of an element — the DOM fallback click point."""
    return browser.evaluate(
        "(a) => { const el = document.querySelector('[data-aid=\"'+a+'\"]'); if (!el) return null; "
        "const r = el.getBoundingClientRect(); "
        "return [Math.round(r.left + r.width/2), Math.round(r.top + r.height/2)]; }", aid)


def read_live_state(browser, aids) -> list:
    """Re-read the live state of many elements at once (cheap: no scroll, no vision).

    Covers text values, checkbox/radio checked state, and the selected option of a
    dropdown — everything a user action can change without changing the page's
    structure. Returns a parallel list of dicts (None where the element is gone).
    """
    if not aids:
        return []
    return browser.evaluate(
        """(aids) => aids.map(a => {
             const el = document.querySelector('[data-aid="'+a+'"]');
             if (!el) return null;
             const out = { value: (el.value !== undefined) ? String(el.value) : '' };
             const t = (el.getAttribute('type') || '').toLowerCase();
             if (t === 'checkbox' || t === 'radio') out.checked = !!el.checked;
             if (el.tagName === 'SELECT' && el.options) {
               const s = el.options[el.selectedIndex];
               out.selected = s ? (s.textContent || '').trim() : '';
             }
             return out;
           })""", list(aids)) or []


# VISION-RECONCILE: for boxes that matched NO inventoried element — a control wired
# purely through addEventListener, with no role, tabindex or pointer cursor for the
# DOM rules above to catch — find the real node under the box, stamp it a fresh
# data-aid, and promote it to a first-class element.
_REGISTER_JS = """(args) => {
  const pts = args[0]; let base = args[1];
  // Structural containers. A detected box often covers a whole group rather than
  // one control, and registering the container would offer the agent a "button"
  // that does nothing when clicked.
  const BIG = ['BODY','HTML','MAIN','SECTION','HEADER','FOOTER','NAV','UL','OL','FORM',
               'FIELDSET','LEGEND','LABEL','DL','TABLE','TBODY','THEAD','TR','ARTICLE','ASIDE'];
  const CONTROL_SEL = 'input,button,select,textarea,a,[role=button]';
  const interactive = n => n && (['INPUT','TEXTAREA','SELECT','BUTTON','A'].includes(n.tagName)
                                 || (n.getAttribute && n.getAttribute('role') === 'button'));
  return pts.map(([x, y]) => {
    let el = document.elementFromPoint(x, y);
    if (!el) return null;
    // Walk up looking for EITHER an already-inventoried ancestor (data-aid) or a
    // native control. Checking data-aid matters as much as the tag check: an
    // icon-button like <div class=icon><i>trash</i></div> is inventoried on the
    // DIV, but the box centre lands on the inner <i>, which is not a native tag.
    // Without this the <i> would be registered as a brand-new element and the
    // same button would appear twice under two different ids.
    let cur = el, hops = 0, owner = null;
    while (cur && hops < 5) {
      if (cur.getAttribute && cur.getAttribute('data-aid')) { owner = cur; break; }
      if (interactive(cur)) { owner = cur; break; }
      cur = cur.parentElement; hops++;
    }
    const t = owner || el;
    if (!t || BIG.includes(t.tagName)) return null;
    let aid = t.getAttribute('data-aid');
    if (aid) return { aid: parseInt(aid), existing: true };
    // If this node WRAPS a real control, the control itself is the thing to act
    // on — and it is already in the inventory. Registering the wrapper too would
    // list the same button twice under two different ids. Checking for any
    // descendant data-aid (not just native tags) also catches rows of custom
    // controls, e.g. a flex container holding several icon-buttons.
    if (t.querySelector && (t.querySelector(CONTROL_SEL) || t.querySelector('[data-aid]'))) return null;
    const r = t.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return null;
    // A box covering half the screen is a background/overlay, not a control.
    if (r.width * r.height > 0.5 * window.innerWidth * window.innerHeight) return null;
    aid = base++;
    t.setAttribute('data-aid', String(aid));
    return {
      aid, existing: false, tag: t.tagName, type: (t.getAttribute('type') || '').toLowerCase(),
      name: t.getAttribute('name') || t.getAttribute('aria-label') || '',
      href: t.getAttribute('href') || '', value: (t.value !== undefined ? String(t.value) : ''),
      title: t.getAttribute('title') || '',
      text: ((t.innerText || t.textContent || '') + '').trim().slice(0, 60),
      px: Math.round(r.left + window.scrollX), py: Math.round(r.top + window.scrollY),
      w: Math.round(r.width), h: Math.round(r.height)
    };
  });
}"""


def next_free_aid(browser, floor: int) -> int:
    """Smallest id at or above `floor` that no element on the page already uses.

    build_inventory re-stamps ids 1..N on every scan, but vision-only elements are
    not inventory candidates, so they keep the high id they were given earlier. If
    the vision counter simply restarted at its floor each scan, a newly discovered
    control would be stamped with an id another element already holds — and since
    querySelector returns the FIRST match, the new element becomes permanently
    unreachable while its id silently points at the old one.
    """
    highest = browser.evaluate("""() => {
      let max = 0;
      document.querySelectorAll('[data-aid]').forEach(el => {
        const v = parseInt(el.getAttribute('data-aid'), 10);
        if (!isNaN(v) && v > max) max = v;
      });
      return max;
    }""") or 0
    return max(int(floor), int(highest) + 1)


def register_points(browser, centers, base):
    """Promote unmatched vision boxes into real, clickable elements.

    `centers` are viewport (x,y) points of boxes that matched nothing in the
    inventory. `base` is the first data-aid to hand out. Returns a parallel list,
    with None where there is nothing real under the point.
    """
    if not centers:
        return []
    try:
        return browser.evaluate(_REGISTER_JS, [[list(c) for c in centers], base]) or []
    except Exception as ex:
        log.warning("vision-reconcile failed: %s", ex)
        return [None] * len(centers)
