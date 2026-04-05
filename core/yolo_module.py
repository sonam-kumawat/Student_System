"""
yolo_module.py ─ Thin wrapper around Ultralytics YOLOv8.

Functions
---------
load_yolo_model()     : Load (and cache) the YOLOv8 model.
detect_objects_yolo() : Run inference, return person + phone detections.
"""

import numpy as np
from ultralytics import YOLO

from core.config import (
    YOLO_MODEL,
    YOLO_CONF_THRESHOLD,
    PERSON_CLASS_ID,
    PHONE_CLASS_ID,
)

# Module-level cache — avoids reloading the model on every frame
_model_cache: YOLO | None = None


# ─────────────────────────────────────────────────────────────────────────────
def load_yolo_model(model_path: str = YOLO_MODEL) -> YOLO:
    """
    Load YOLOv8 model from *model_path*.

    The first call downloads the weights automatically (~6 MB for yolov8n).
    Subsequent calls return the cached model instantly.
    """
    global _model_cache
    if _model_cache is None:
        print(f"[INFO] Loading YOLO model: {model_path} (downloads on first run)…")
        _model_cache = YOLO(model_path)
        print("[INFO] YOLO model loaded successfully.")
    return _model_cache


# ─────────────────────────────────────────────────────────────────────────────
def detect_objects_yolo(frame: np.ndarray, model: YOLO) -> list:
    """
    Run YOLOv8 inference on a single BGR *frame*.

    Only 'person' (class 0) and 'cell phone' (class 67) detections are
    returned — everything else is discarded to keep things fast.

    Returns
    -------
    List of dicts:
        class_id   : int   — COCO class ID
        label      : str   — human-readable class name
        confidence : float — confidence percentage (0–100)
        bbox       : tuple — (x1, y1, x2, y2) in pixel coords
    """
    results = model(frame, conf=YOLO_CONF_THRESHOLD, verbose=False)[0]

    detections = []
    for box in results.boxes:
        class_id = int(box.cls[0])

        # Filter: only care about person and cell phone
        if class_id not in (PERSON_CLASS_ID, PHONE_CLASS_ID):
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf_pct = round(float(box.conf[0]) * 100.0, 1)
        label = results.names[class_id]

        detections.append(
            {
                "class_id": class_id,
                "label": label,
                "confidence": conf_pct,
                "bbox": (x1, y1, x2, y2),
            }
        )

    return detections
