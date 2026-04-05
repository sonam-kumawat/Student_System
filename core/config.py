"""
config.py ─ Central configuration for the AI Smart Attendance System.

All tuneable constants live here so you can tweak behaviour without
touching any other file.

Face stack: MediaPipe FaceDetection + OpenCV LBPH (no dlib required).
"""

# ── Face Detection & Recognition ──────────────────────────────────────────────

# LBPH confidence threshold: LOWER distance = BETTER match.
# Values in practice:
#   0–50  : Excellent match (same lighting / angle as training image)
#   50–80 : Good match (slightly different conditions)
#   80+   : Likely a different person → labelled "Unknown"
# Raise this if too many false "Unknown" results; lower it to be stricter.
LBPH_CONFIDENCE_THRESHOLD: float = 80.0

# Resize factor applied BEFORE face detection to speed up processing.
# 0.5 = half resolution → ~4× faster.
FRAME_SCALE: float = 0.5

# ── YOLO Object Detection ─────────────────────────────────────────────────────

# YOLOv8 nano model — smallest and fastest; auto-downloads on first run.
YOLO_MODEL: str = "yolov8n.pt"

# Minimum confidence to accept a YOLO detection (0–1).
YOLO_CONF_THRESHOLD: float = 0.40

# COCO dataset class IDs used by this system.
PERSON_CLASS_ID: int = 0   # 'person'
PHONE_CLASS_ID: int = 67   # 'cell phone'

# ── Behaviour Analysis ────────────────────────────────────────────────────────

# Pixel drift in the face x-centre over a rolling window that triggers
# the "Distracted" label (head turned left / right).
HEAD_TURN_THRESHOLD: int = 60

# Number of recent frames to consider when computing x-drift.
HEAD_TURN_WINDOW: int = 15

# Maximum Euclidean distance (pixels) between a phone bbox centre and a
# face bbox centre for the phone to be considered "near the face".
PHONE_PROXIMITY_PX: int = 130

# Minimum seconds between two violation screenshots for the same student.
VIOLATION_COOLDOWN_SECS: int = 30

# ── Paths ─────────────────────────────────────────────────────────────────────

STUDENTS_DIR: str = "students"       # Folder with student face images
VIOLATIONS_DIR: str = "violations"   # Folder where phone-usage screenshots go
ATTENDANCE_CSV: str = "attendance.csv"
