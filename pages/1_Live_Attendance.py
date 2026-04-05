"""
1_Live_Attendance.py — Real-time webcam attendance + behaviour tracking.

How it works
------------
• A checkbox toggles the OpenCV camera loop.
• Each frame is processed: faces recognised → YOLO run → behaviour classified.
• Attendance is marked (once per student per session) and drawn on the frame.
• The processed frame is pushed to a Streamlit image placeholder.
• A sidebar panel shows live per-student status cards.
• Violation screenshots are throttled to one per student per 30 seconds.
"""

import sys
import os
import time
from datetime import datetime

import cv2
import streamlit as st

# ── Add project root to path so 'core' is importable ─────────────────────────
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.face_module       import load_known_faces, recognize_faces
from core.yolo_module       import load_yolo_model, detect_objects_yolo
from core.behaviour_module  import analyze_behavior, reset_history, BEHAVIOUR_META
from core.attendance_module import mark_attendance, load_attendance
from core.utils             import (
    draw_face_box, draw_yolo_box, draw_warning,
    draw_hud, save_violation_screenshot, frame_to_rgb,
)
from core.config            import VIOLATION_COOLDOWN_SECS

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Live Attendance | AI Attendance",
    page_icon="📷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #08081a; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f2e 0%, #1a1840 100%);
        border-right: 1px solid #2a2a5a;
    }
    [data-testid="stSidebar"] * { color: #c8c8ff !important; }
    h1,h2,h3 { color: #e8e8ff !important; }
    p, li { color: #a0a0c8; }

    .student-card {
        background: #12123a;
        border: 1px solid #2e2e7a;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
        display: flex;
        align-items: center;
        gap: 0.7rem;
    }
    .student-name  { font-weight: 700; color: #c8c8ff; font-size: 0.95rem; }
    .student-conf  { color: #6868a8; font-size: 0.78rem; }

    .badge {
        padding: 3px 10px; border-radius: 20px;
        font-size: 0.78rem; font-weight: 600; white-space: nowrap;
    }
    .badge-attentive  { background:#0a2e18; color:#4ade80; }
    .badge-distracted { background:#2e1e00; color:#fbbf24; }
    .badge-phone      { background:#2e0a0a; color:#f87171; }

    [data-testid="metric-container"] {
        background: #12123a; border: 1px solid #2e2e7a;
        border-radius: 12px; padding: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Page header ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <h1 style="font-size:2rem; font-weight:700;
               background:linear-gradient(90deg,#818cf8,#60a5fa);
               -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
        📷 Live Attendance
    </h1>
    <p style="color:#7878a8; margin-top:-0.5rem;">
        Face recognition + YOLO behaviour analysis in real-time
    </p>
    """,
    unsafe_allow_html=True,
)

# ─── Session state ────────────────────────────────────────────────────────────
if "last_violation_time" not in st.session_state:
    st.session_state.last_violation_time = {}   # {name: timestamp}
if "attendance_log"      not in st.session_state:
    st.session_state.attendance_log      = []   # [{name, behaviour, time}]
if "frame_count"         not in st.session_state:
    st.session_state.frame_count         = 0

# ─── Sidebar controls ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    run = st.checkbox("▶ Start Camera", value=False, key="cam_running")

    st.markdown("---")
    st.markdown("### 👥 Detected Students")
    detection_sidebar = st.empty()   # updated every N frames

    st.markdown("---")
    if st.button("🔄 Reload Student Database"):
        st.cache_resource.clear()
        st.rerun()

    if st.button("🗑️ Reset Session"):
        from core.attendance_module import reset_session
        from core.behaviour_module  import reset_history
        reset_session()
        reset_history()
        st.session_state.attendance_log      = []
        st.session_state.last_violation_time = {}
        st.success("Session reset!")

# ─── Main layout ──────────────────────────────────────────────────────────────
feed_col, info_col = st.columns([3, 1], gap="medium")

with feed_col:
    frame_placeholder = st.empty()

with info_col:
    st.markdown("#### 📊 Session Stats")
    metric_marked    = st.empty()
    metric_attentive = st.empty()
    metric_warning   = st.empty()
    st.markdown("---")
    st.markdown("#### 🕒 Latest Events")
    events_placeholder = st.empty()


# ─── Load models (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading face database …")
def get_known_faces():
    return load_known_faces()

@st.cache_resource(show_spinner="Loading YOLO model (auto-download on first run)…")
def get_yolo_model():
    return load_yolo_model()


# ─── Camera loop ─────────────────────────────────────────────────────────────
if run:
    recognizer, known_names = get_known_faces()
    yolo_model              = get_yolo_model()

    if not known_names:
        st.warning(
            "⚠️ No students registered yet. "
            "Go to **👤 Register Student** first, then come back."
        )
        st.stop()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("❌ Could not open webcam. Make sure it is connected and not in use.")
        st.stop()

    prev_time = time.time()
    frame_count = 0

    while st.session_state.get("cam_running", False):
        ret, frame = cap.read()
        if not ret:
            st.warning("⚠️ Camera feed lost. Please restart.")
            break

        frame_count += 1

        # ── Inference ────────────────────────────────────────────────────────
        faces      = recognize_faces(frame, recognizer, known_names)
        yolo_dets  = detect_objects_yolo(frame, yolo_model)

        has_warning  = False
        current_info = []   # collected this frame for sidebar / events

        for face in faces:
            name       = face["name"]
            conf       = face["confidence"]
            location   = face["location"]
            behaviour  = analyze_behavior(name, location, yolo_dets)

            # Mark attendance (no-op if already marked)
            newly_marked = mark_attendance(name, behaviour)
            if newly_marked:
                st.session_state.attendance_log.append(
                    {
                        "name":      name,
                        "behaviour": behaviour,
                        "time":      datetime.now().strftime("%H:%M:%S"),
                    }
                )

            # Draw boxes
            draw_face_box(frame, name, behaviour, location, conf)

            # Warning + violation screenshot
            if behaviour in ("Distracted", "Using Phone"):
                has_warning = True
                warning_msg = f"{name} is {behaviour}!"
                draw_warning(frame, warning_msg)

                if behaviour == "Using Phone":
                    last = st.session_state.last_violation_time.get(name, 0)
                    if time.time() - last >= VIOLATION_COOLDOWN_SECS:
                        save_violation_screenshot(frame, name)
                        st.session_state.last_violation_time[name] = time.time()

            current_info.append({"name": name, "behaviour": behaviour, "conf": conf})

        # Draw YOLO boxes (persons + phones)
        for det in yolo_dets:
            draw_yolo_box(frame, det)

        # FPS HUD
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        draw_hud(frame, len([f for f in faces if f["name"] != "Unknown"]), fps)

        # ── Push frame to Streamlit ───────────────────────────────────────────
        frame_placeholder.image(frame_to_rgb(frame), channels="RGB", use_container_width=True)

        # ── Update sidebar + stats every 15 frames (reduce Streamlit overhead) ─
        if frame_count % 15 == 0:
            # Sidebar student cards
            cards_html = ""
            for info in current_info:
                beh = info["behaviour"]
                badge_class = {
                    "Attentive":   "badge-attentive",
                    "Distracted":  "badge-distracted",
                    "Using Phone": "badge-phone",
                }.get(beh, "badge-attentive")
                emoji = BEHAVIOUR_META.get(beh, {}).get("emoji", "")
                cards_html += f"""
                <div class="student-card">
                    <span style="font-size:1.4rem;">👤</span>
                    <div>
                        <div class="student-name">{info['name']}</div>
                        <div class="student-conf">Confidence: {info['conf']:.0f}%</div>
                    </div>
                    <span class="badge {badge_class}">{emoji} {beh}</span>
                </div>"""

            if not cards_html:
                cards_html = "<p style='color:#555588; font-size:0.85rem;'>No faces detected</p>"
            detection_sidebar.markdown(cards_html, unsafe_allow_html=True)

            # Metrics
            total_marked    = len(st.session_state.attendance_log)
            attentive_count = sum(1 for e in st.session_state.attendance_log if e["behaviour"] == "Attentive")
            warning_count   = sum(1 for e in st.session_state.attendance_log if e["behaviour"] != "Attentive")

            metric_marked.metric("✅ Marked",    total_marked)
            metric_attentive.metric("😊 Attentive", attentive_count)
            metric_warning.metric("⚠️ Warnings",  warning_count)

            # Events list (last 5)
            log = st.session_state.attendance_log[-5:][::-1]
            events_html = ""
            for ev in log:
                beh = ev["behaviour"]
                col_map = {"Attentive": "#4ade80", "Distracted": "#fbbf24", "Using Phone": "#f87171"}
                c = col_map.get(beh, "#a0a0c8")
                events_html += (
                    f"<div style='font-size:0.78rem; color:#a0a0c8; margin-bottom:4px;'>"
                    f"<span style='color:{c}; font-weight:600;'>{ev['name']}</span> "
                    f"— <span style='color:{c};'>{beh}</span> "
                    f"<span style='color:#555588;'>@ {ev['time']}</span></div>"
                )
            if not events_html:
                events_html = "<p style='color:#555588; font-size:0.8rem;'>No events yet</p>"
            events_placeholder.markdown(events_html, unsafe_allow_html=True)

    cap.release()

else:
    # ── Idle state ────────────────────────────────────────────────────────────
    frame_placeholder.markdown(
        """
        <div style="background:#12123a; border:2px dashed #2e2e7a; border-radius:16px;
                    text-align:center; padding:4rem 2rem; color:#4444aa;">
            <div style="font-size:4rem; margin-bottom:1rem;">📷</div>
            <h3 style="color:#6868c8 !important;">Camera is off</h3>
            <p style="color:#4444aa;">Check <strong style="color:#818cf8;">▶ Start Camera</strong>
            in the sidebar to begin</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_marked.metric("✅ Marked",    len(st.session_state.attendance_log))
    attentive_c = sum(1 for e in st.session_state.attendance_log if e["behaviour"] == "Attentive")
    warning_c   = sum(1 for e in st.session_state.attendance_log if e["behaviour"] != "Attentive")
    metric_attentive.metric("😊 Attentive", attentive_c)
    metric_warning.metric("⚠️ Warnings",  warning_c)
