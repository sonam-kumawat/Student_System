"""
face_module.py ─ Face detection (Haar Cascade) + Recognition (OpenCV LBPH)

NO dlib, face_recognition, or mediapipe required.
Everything runs pure OpenCV.

Stack
-----
• OpenCV Haar Cascade      — fast, built-in face detection
• OpenCV LBPH Recognizer   — classic face-ID algorithm

Functions
---------
load_known_faces()         : Train LBPH on student images; return (recognizer, names).
recognize_faces()          : Detect + identify faces in a BGR frame.
register_face_from_image() : Validate + save a face numpy array.
register_face_from_pil()   : PIL image wrapper (for Streamlit widgets).
detect_faces_in_image()    : Return face count (used for upload validation UI).
"""

import os
import cv2
import numpy as np
from PIL import Image

from core.config import (
    STUDENTS_DIR,
    FRAME_SCALE,
    LBPH_CONFIDENCE_THRESHOLD,
)

# ── Supported image extensions ────────────────────────────────────────────────
_SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# ── OpenCV Haar Cascade singleton ─────────────────────────────────────────────
_detector_cache = None

def _get_detector() -> cv2.CascadeClassifier:
    """Return a shared Haar Cascade instance."""
    global _detector_cache
    if _detector_cache is None:
        _detector_cache = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _detector_cache


# ── Internal helpers ──────────────────────────────────────────────────────────

def _detect_faces(image_bgr: np.ndarray) -> list:
    """
    Detect faces using Haar Cascades. Wait, Haar Cascade works better on grayscale.
    Returns: List of (x, y, w, h) pixel bounding boxes.
    """
    gray     = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    detector = _get_detector()
    # scaleFactor=1.1, minNeighbors=5 works well for standard usage
    boxes    = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    # cascade returns a tuple or array, we want a list of tuples
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in boxes]


def _crop_face(
    gray: np.ndarray,
    x: int, y: int, w: int, h: int,
    size: tuple = (150, 150),
) -> np.ndarray | None:
    """Crop a face region from a grayscale image and resize to *size*."""
    # Small padding to include forehead / chin (improves LBPH accuracy)
    pad_x = int(w * 0.10)
    pad_y = int(h * 0.10)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(gray.shape[1], x + w + pad_x)
    y2 = min(gray.shape[0], y + h + pad_y)

    face = gray[y1:y2, x1:x2]
    if face.size == 0:
        return None
    return cv2.resize(face, size)


# ── Public API ────────────────────────────────────────────────────────────────

def load_known_faces(folder: str = STUDENTS_DIR) -> tuple:
    """
    Scan *folder* for student images, detect each face with MediaPipe,
    and train an OpenCV LBPH Face Recognizer.

    Returns
    -------
    recognizer : cv2.face.LBPHFaceRecognizer | None
        Trained recognizer, or None if no valid images were found.
    known_names : list[str]
        Student names indexed by LBPH label integer.
    """
    os.makedirs(folder, exist_ok=True)

    face_crops: list = []
    labels:     list = []
    known_names: list = []

    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith(_SUPPORTED_EXT):
            continue

        name     = os.path.splitext(filename)[0]
        img_path = os.path.join(folder, filename)

        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"[WARNING] Cannot read '{filename}' — skipping.")
            continue

        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        boxes    = _detect_faces(img_bgr)

        if not boxes:
            print(f"[WARNING] No face found in '{filename}' — skipping.")
            continue

        # Use the first detected face (largest area)
        x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
        crop = _crop_face(img_gray, x, y, w, h)

        if crop is not None:
            label = len(known_names)
            known_names.append(name)
            face_crops.append(crop)
            labels.append(label)

    if not face_crops:
        print("[INFO] No student faces loaded. Register students first.")
        return None, []

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1, neighbors=8, grid_x=8, grid_y=8
    )
    recognizer.train(face_crops, np.array(labels, dtype=np.int32))
    print(f"[INFO] LBPH trained on {len(known_names)} student(s): {known_names}")
    return recognizer, known_names


def recognize_faces(
    frame: np.ndarray,
    recognizer,          # cv2.face.LBPHFaceRecognizer or None
    known_names: list,
) -> list:
    """
    Detect and recognise all faces in a BGR *frame*.

    Returns
    -------
    List of dicts:
        name       : str   — student name or "Unknown"
        location   : tuple — (top, right, bottom, left) in original frame coords
        confidence : float — 0–100 % (0 for Unknown)
    """
    if recognizer is None or not known_names:
        return []

    # Downscale for speed
    small      = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
    small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    scale      = 1.0 / FRAME_SCALE

    boxes   = _detect_faces(small)
    results = []

    for (x, y, w, h) in boxes:
        crop = _crop_face(small_gray, x, y, w, h)
        if crop is None:
            continue

        label, lbph_conf = recognizer.predict(crop)

        # LBPH confidence: lower = better match
        if lbph_conf < LBPH_CONFIDENCE_THRESHOLD:
            name     = known_names[label]
            # Map LBPH distance to a 0–100 % display confidence
            conf_pct = round(max(0.0, (1.0 - lbph_conf / LBPH_CONFIDENCE_THRESHOLD)) * 100.0, 1)
        else:
            name     = "Unknown"
            conf_pct = 0.0

        # Scale bounding box back to original frame size
        x1 = int(x * scale)
        y1 = int(y * scale)
        x2 = int((x + w) * scale)
        y2 = int((y + h) * scale)

        # Return as (top, right, bottom, left) — keeps utils.py draw_face_box compatible
        results.append(
            {
                "name":       name,
                "location":   (y1, x2, y2, x1),   # top, right, bottom, left
                "confidence": conf_pct,
            }
        )

    return results


def register_face_from_image(img_bgr: np.ndarray, name: str) -> tuple:
    """
    Validate that *img_bgr* contains exactly one face, then save to students/.

    Returns
    -------
    (success: bool, message: str)
    """
    name = name.strip()
    if not name:
        return False, "❌ Please enter a student name."

    boxes = _detect_faces(img_bgr)

    if not boxes:
        return False, "❌ No face detected. Try a clearer, well-lit photo."
    if len(boxes) > 1:
        return (
            False,
            f"⚠️ {len(boxes)} faces detected. Use a single-person photo.",
        )

    os.makedirs(STUDENTS_DIR, exist_ok=True)
    save_path = os.path.join(STUDENTS_DIR, f"{name}.jpg")
    cv2.imwrite(save_path, img_bgr)
    return True, f"✅ **{name}** registered successfully! Saved to `{save_path}`."


def register_face_from_pil(pil_image: Image.Image, name: str) -> tuple:
    """
    Convenience wrapper: accepts a PIL Image (from st.camera_input /
    st.file_uploader) and delegates to register_face_from_image().
    """
    rgb_arr = np.array(pil_image.convert("RGB"))
    bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    return register_face_from_image(bgr_arr, name)


def detect_faces_in_image(image_bgr: np.ndarray) -> int:
    """Return the number of faces detected in an image (for UI feedback)."""
    return len(_detect_faces(image_bgr))
