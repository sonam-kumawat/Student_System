"""
behaviour_module.py ─ Per-student behaviour classification.

Logic (priority order)
-----------------------
1. Using Phone  — YOLO detects a phone within PHONE_PROXIMITY_PX of the face.
2. Distracted   — face x-centre has drifted > HEAD_TURN_THRESHOLD px over the
                   last HEAD_TURN_WINDOW frames (head turned left / right).
3. Attentive    — face is present and stable.
(No face in frame → caller should label the student "Absent".)

State
-----
A per-student deque of recent face x-centres is kept in module-level dicts so
it persists across frames within a single camera session.
"""

from collections import defaultdict, deque
import numpy as np

from core.config import (
    HEAD_TURN_THRESHOLD,
    HEAD_TURN_WINDOW,
    PHONE_CLASS_ID,
    PHONE_PROXIMITY_PX,
)

# ── UI metadata (colour + emoji) for each behaviour label ─────────────────────
BEHAVIOUR_META: dict = {
    "Attentive":   {"color_bgr": (0, 200, 80),    "emoji": "✅", "hex": "#00c850"},
    "Distracted":  {"color_bgr": (0, 165, 255),   "emoji": "⚠️", "hex": "#ffa500"},
    "Using Phone": {"color_bgr": (0, 0, 220),     "emoji": "🚫", "hex": "#dc0000"},
    "Absent":      {"color_bgr": (150, 150, 150), "emoji": "❓", "hex": "#969696"},
}

# Module-level state: name → deque of recent face x-centres
_face_x_history: dict = defaultdict(lambda: deque(maxlen=HEAD_TURN_WINDOW))


# ── Internal helpers ──────────────────────────────────────────────────────────

def _bbox_centre(bbox: tuple) -> tuple:
    """Return (cx, cy) for a bbox given as (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def _face_loc_to_bbox(location: tuple) -> tuple:
    """Convert face_recognition (top, right, bottom, left) → (x1, y1, x2, y2)."""
    top, right, bottom, left = location
    return (left, top, right, bottom)


def _euclidean(pt_a: tuple, pt_b: tuple) -> float:
    """Euclidean distance between two (x, y) points."""
    return float(np.hypot(pt_a[0] - pt_b[0], pt_a[1] - pt_b[1]))


# ── Public API ────────────────────────────────────────────────────────────────

def analyze_behavior(
    name: str,
    face_location: tuple,
    yolo_detections: list,
) -> str:
    """
    Determine the behaviour label for a recognised student.

    Parameters
    ----------
    name           : Student name (used to look up / update frame history).
    face_location  : (top, right, bottom, left) from face_recognition.
    yolo_detections: Output of detect_objects_yolo() for the current frame.

    Returns
    -------
    One of: "Attentive", "Distracted", "Using Phone"
    """
    face_bbox = _face_loc_to_bbox(face_location)
    face_cx, face_cy = _bbox_centre(face_bbox)

    # 1. Update rolling x-centre history for this student
    _face_x_history[name].append(face_cx)

    # 2. Phone proximity check (highest priority)
    phone_bboxes = [
        d["bbox"] for d in yolo_detections if d["class_id"] == PHONE_CLASS_ID
    ]
    face_centre = (face_cx, face_cy)
    for phone_bbox in phone_bboxes:
        phone_centre = _bbox_centre(phone_bbox)
        if _euclidean(face_centre, phone_centre) < PHONE_PROXIMITY_PX:
            return "Using Phone"

    # 3. Head-turn check — need at least 3 frames of history
    history = _face_x_history[name]
    if len(history) >= 3:
        x_drift = int(max(history)) - int(min(history))
        if x_drift > HEAD_TURN_THRESHOLD:
            return "Distracted"

    # 4. Default: attentive
    return "Attentive"


def reset_history(name: str | None = None) -> None:
    """
    Clear the rolling face-position history.

    Parameters
    ----------
    name : Student name to reset. If None, clears ALL students.
    """
    if name:
        _face_x_history[name].clear()
    else:
        _face_x_history.clear()


def get_history_snapshot() -> dict:
    """Return a copy of current face history (useful for debugging)."""
    return {k: list(v) for k, v in _face_x_history.items()}
