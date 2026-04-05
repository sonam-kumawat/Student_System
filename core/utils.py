"""
utils.py ─ OpenCV drawing helpers + violation screenshot utility.

All draw_* functions modify the frame in-place and return None.
frame_to_rgb() converts BGR → RGB for Streamlit display.
"""

import os
import cv2
import numpy as np
from datetime import datetime

from core.config import VIOLATIONS_DIR
from core.behaviour_module import BEHAVIOUR_META


# ─────────────────────────────────────────────────────────────────────────────
# Face bounding box + label
# ─────────────────────────────────────────────────────────────────────────────

def draw_face_box(
    frame: np.ndarray,
    name: str,
    behaviour: str,
    location: tuple,
    confidence: float = 0.0,
) -> None:
    """
    Draw a coloured face bounding box and behaviour label on *frame*.

    Parameters
    ----------
    location : (top, right, bottom, left) from face_recognition
    """
    top, right, bottom, left = location
    meta = BEHAVIOUR_META.get(behaviour, BEHAVIOUR_META["Attentive"])
    color = meta["color_bgr"]
    emoji = meta["emoji"]

    # ── Rectangle ─────────────────────────────────────────────────────────────
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

    # ── Name + confidence below the box ───────────────────────────────────────
    name_label = f"{name}  {confidence:.0f}%" if confidence > 0 else name
    (lw, lh), _ = cv2.getTextSize(name_label, cv2.FONT_HERSHEY_DUPLEX, 0.60, 1)
    # Filled rectangle behind the text
    cv2.rectangle(
        frame,
        (left, bottom),
        (left + lw + 6, bottom + lh + 8),
        color,
        cv2.FILLED,
    )
    cv2.putText(
        frame, name_label,
        (left + 3, bottom + lh + 2),
        cv2.FONT_HERSHEY_DUPLEX, 0.60,
        (255, 255, 255), 1,
    )

    # ── Behaviour label above the box ─────────────────────────────────────────
    beh_label = f"{behaviour}"
    cv2.putText(
        frame, beh_label,
        (left, top - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62,
        color, 2,
    )


# ─────────────────────────────────────────────────────────────────────────────
# YOLO bounding box
# ─────────────────────────────────────────────────────────────────────────────

def draw_yolo_box(frame: np.ndarray, detection: dict) -> None:
    """
    Draw a YOLO detection bounding box with label + confidence.

    Colour scheme:
        cell phone → orange
        person     → dodger-blue
    """
    x1, y1, x2, y2 = detection["bbox"]
    label = detection["label"]
    conf = detection["confidence"]

    # Orange for phone, Blue for person
    color = (0, 165, 255) if label == "cell phone" else (255, 100, 0)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    text = f"{label} {conf:.0f}%"
    cv2.putText(
        frame, text,
        (x1, max(y1 - 8, 12)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.50,
        color, 2,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Warning overlay
# ─────────────────────────────────────────────────────────────────────────────

def draw_warning(frame: np.ndarray, text: str) -> None:
    """
    Draw a semi-transparent red warning banner at the top of *frame*.
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (0, 0, 180), cv2.FILLED)
    # Blend: 60 % overlay, 40 % original
    cv2.addWeighted(overlay, 0.60, frame, 0.40, 0, frame)
    cv2.putText(
        frame, f"!!  {text}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75,
        (255, 255, 255), 2,
    )


# ─────────────────────────────────────────────────────────────────────────────
# HUD overlay
# ─────────────────────────────────────────────────────────────────────────────

def draw_hud(frame: np.ndarray, student_count: int, fps: float | None = None) -> None:
    """
    Draw a subtle info badge in the top-right corner.
    """
    h, w = frame.shape[:2]
    parts = [f"Students: {student_count}"]
    if fps is not None:
        parts.append(f"FPS: {fps:.1f}")
    text = "  |  ".join(parts)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.putText(
        frame, text,
        (w - tw - 10, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.50,
        (180, 180, 180), 1,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Violation screenshot
# ─────────────────────────────────────────────────────────────────────────────

def save_violation_screenshot(frame: np.ndarray, name: str) -> str:
    """
    Save a timestamped JPEG of a phone-usage violation.

    Returns
    -------
    Absolute path to the saved file.
    """
    os.makedirs(VIOLATIONS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{name}_{ts}.jpg"
    path = os.path.join(VIOLATIONS_DIR, filename)
    cv2.imwrite(path, frame)
    print(f"[VIOLATION] Screenshot saved → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Colour-space conversion for Streamlit
# ─────────────────────────────────────────────────────────────────────────────

def frame_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR (OpenCV) frame to RGB (Streamlit / Pillow)."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
