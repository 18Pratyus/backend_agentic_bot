"""
Every tunable value for the browser MCP server, in ONE place.

Nothing here reads the network or the host-app database — this process only knows
how to drive a browser and look at it. Model/LLM settings deliberately live in the
host-app, not here: this server has no brain, it only has hands and eyes.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------------- Browser (Playwright) ----------------
# HEADLESS=False so the user can WATCH the agent work — that visibility is half the
# product ("show me proof you logged in"). Flip to True for unattended runs.
# A deployed container has no display server, so BROWSER_HEADLESS=true must be
# set there — proof still works, since screenshots are captured either way.
HEADLESS = os.environ.get("BROWSER_HEADLESS", "false").lower() == "true"
SLOW_MO_MS = 300                      # delay between actions, so a human can follow along
VIEWPORT = {"width": 1280, "height": 800}

# device_scale_factor=1 is NOT cosmetic: it makes screenshot pixels equal click
# pixels. On a retina default (2), every vision-detected box would be at double the
# coordinate the mouse needs, and every click would land in the wrong place.
DEVICE_SCALE_FACTOR = 1

NAV_TIMEOUT_MS = 60_000

# ---------------- Page-readiness gate ----------------
# See browser/page_waiter.py for what each of these actually gates.
DOM_QUIET_MS = 600                    # no DOM mutation for this long => page stopped changing
STREAM_AGE_S = 6.0                    # a request open longer than this is a stream, not a load
READY_WARN_MS = 9_000                 # log a warning if still waiting after this
READY_CAP_MS = 25_000                 # hard stop; proceed with whatever we have

# ---------------- Perception: OmniParser YOLO ----------------
# Exact config carried over from the tested browser_agent project — do not tune
# blindly, these values were chosen against real pages.
YOLO_REPO = "microsoft/OmniParser-v2.0"
YOLO_FILE = "icon_detect/model.pt"
DETECT_CONF = 0.10                    # keep boxes scoring >= 10% (low on purpose: recall > precision)
DETECT_IOU = 0.5                      # drop overlapping duplicate boxes
DETECT_IMGSZ = 1280                   # detection input size

OCR_LANGS = ["en"]

# ---------------- Full-page scan ----------------
MAX_VIEWPORTS = 20                    # safety cap on how many screens we scroll through
SCROLL_SETTLE_MS = 400                # wait after each scroll step before looking

# ---------------- Files ----------------
SHOTS_DIR = BASE_DIR / "screenshots"
SHOTS_DIR.mkdir(exist_ok=True)

LIVE_SHOT = SHOTS_DIR / "live.png"              # the frame perception just looked at
ANNOTATED_SHOT = SHOTS_DIR / "live_annotated.png"  # same frame with boxes drawn on it
