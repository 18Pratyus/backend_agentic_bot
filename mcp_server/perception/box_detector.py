"""
WHERE things are — the OmniParser YOLO detector.

Given a screenshot, returns a bounding box around every thing that looks
interactable. This is the "square out all the buttons" step, and it is what makes
the agent work on sites where CSS selectors do not: it reads the rendered pixels,
so a re-styled or re-generated DOM changes nothing about what it finds.

The model is ~850MB and downloads from HuggingFace on FIRST use only, then it is
cached on disk. Loaded once per process (lazy singleton) — reloading per call
would cost seconds every single time.
"""

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

import settings
from logger import get_logger

log = get_logger("box_detector")

_model = None


def _load():
    """Load the YOLO model once; downloads it on the very first run."""
    global _model
    if _model is None:
        log.info("loading OmniParser YOLO (%s) — first run downloads ~850MB ...",
                 settings.YOLO_FILE)
        path = hf_hub_download(repo_id=settings.YOLO_REPO, filename=settings.YOLO_FILE)
        _model = YOLO(path)
        log.info("detector ready")
    return _model


def detect_boxes(pil_image):
    """Detect interactable regions in a screenshot.

    Returns a list of (x1, y1, x2, y2, confidence) in VIEWPORT pixel coordinates.
    """
    result = _load().predict(
        pil_image,
        conf=settings.DETECT_CONF,
        iou=settings.DETECT_IOU,
        imgsz=settings.DETECT_IMGSZ,
        verbose=False,
    )[0]

    boxes = []
    for b in result.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        boxes.append((x1, y1, x2, y2, float(b.conf[0])))

    log.info("detected %d candidate elements", len(boxes))
    return boxes
