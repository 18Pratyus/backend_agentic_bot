"""
Box centre -> real DOM node. The safety check that keeps vision honest.

For each detected box's centre point, ask the page what is ACTUALLY under that
coordinate (document.elementFromPoint) and report what kind of thing it is.

This is what stops the agent typing a username into a social-media icon that the
detector happened to draw an input-shaped box around: vision proposes, the DOM
disposes. It is also how a box gets tied back to its inventory entry, via data-aid.
"""

from logger import get_logger

log = get_logger("dom_mapper")

_MAP_JS = """(pts) => pts.map(([x,y]) => {
  let el = document.elementFromPoint(x, y);
  if (!el) return null;
  const interactive = n => n && (['INPUT','TEXTAREA','SELECT','BUTTON','A'].includes(n.tagName)
                                 || (n.getAttribute && n.getAttribute('role') === 'button'));
  // The point often lands on an inner <span>/<i>; walk up to the control that owns it.
  let cur = el, hops = 0;
  while (cur && !interactive(cur) && hops < 4) { cur = cur.parentElement; hops++; }
  const t = interactive(cur) ? cur : el;
  const tag = t.tagName;
  const itype = ((t.getAttribute && t.getAttribute('type')) || '').toLowerCase();
  const TEXTY = ['','text','email','password','search','tel','url','number'];
  // A text-like INPUT is typeable; submit/checkbox/radio inputs are NOT.
  const editable  = (tag === 'INPUT' && TEXTY.includes(itype)) || tag === 'TEXTAREA' || t.isContentEditable === true;
  const clickable = ['BUTTON','A'].includes(tag)
                    || (t.getAttribute && t.getAttribute('role') === 'button')
                    || (tag === 'INPUT' && ['submit','button','reset','image','checkbox','radio'].includes(itype));
  const aid = (t.getAttribute && t.getAttribute('data-aid')) ? parseInt(t.getAttribute('data-aid')) : null;
  return {
    aid, tag, type: itype,
    name: (t.getAttribute && (t.getAttribute('name') || t.getAttribute('placeholder') || t.getAttribute('aria-label'))) || '',
    href: (t.getAttribute && t.getAttribute('href')) || '',
    value: (t.value !== undefined ? String(t.value) : ''),
    editable, clickable
  };
});"""


def map_points(browser, centers):
    """Return a list of DOM-info dicts, parallel to `centers` (None where nothing)."""
    if not centers:
        return []
    try:
        return browser.evaluate(_MAP_JS, [list(c) for c in centers]) or [None] * len(centers)
    except Exception as ex:
        # Typically "execution context destroyed" — the page navigated mid-pass.
        log.warning("dom map failed: %s", ex)
        return [None] * len(centers)
