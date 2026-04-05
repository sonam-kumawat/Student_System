"""
app.py — AI Smart Attendance System
Main Streamlit entry point (landing / home page).

Run:
    streamlit run app.py
"""

import os
import sys

import streamlit as st

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Smart Attendance",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Dark background ── */
    .stApp { background: #08081a; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f2e 0%, #1a1840 100%);
        border-right: 1px solid #2a2a5a;
    }
    [data-testid="stSidebar"] * { color: #c8c8ff !important; }

    /* ── Navigation links ── */
    [data-testid="stSidebar"] a {
        color: #a78bfa !important;
        font-weight: 600;
    }

    /* ── Cards ── */
    .feature-card {
        background: linear-gradient(135deg, #12123a 0%, #1e1e50 100%);
        border: 1px solid #2e2e7a;
        border-radius: 16px;
        padding: 1.5rem 1.2rem;
        text-align: center;
        transition: transform 0.2s, border-color 0.2s;
        height: 100%;
    }
    .feature-card:hover {
        transform: translateY(-4px);
        border-color: #7b7bff;
    }
    .feature-icon { font-size: 2.8rem; margin-bottom: 0.6rem; }
    .feature-title { color: #c8c8ff; font-weight: 700; font-size: 1.05rem; margin: 0.3rem 0; }
    .feature-desc  { color: #7878a8; font-size: 0.82rem; line-height: 1.4; }

    /* ── Status pills ── */
    .pill-ok  { background: #0a2e18; color: #4ade80; border: 1px solid #166534;
                padding: 4px 12px; border-radius: 20px; font-size: 0.8rem; display: inline-block; }
    .pill-bad { background: #2e0a0a; color: #f87171; border: 1px solid #991b1b;
                padding: 4px 12px; border-radius: 20px; font-size: 0.8rem; display: inline-block; }

    /* ── Headings ── */
    h1, h2, h3 { color: #e8e8ff !important; }
    p, li       { color: #a0a0c8; }

    /* ── Streamlit metric ── */
    [data-testid="metric-container"] {
        background: #12123a;
        border: 1px solid #2e2e7a;
        border-radius: 12px;
        padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align:center; padding: 2.5rem 0 1.5rem;">
        <div style="font-size:4rem; margin-bottom:0.3rem;">🎓</div>
        <h1 style="font-size:2.8rem; font-weight:700;
                   background: linear-gradient(90deg, #818cf8, #a78bfa, #60a5fa);
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                   margin-bottom:0.5rem;">
            AI Smart Attendance System
        </h1>
        <p style="color:#7878a8; font-size:1.05rem; max-width:600px; margin:0 auto;">
            Real-time face recognition · YOLO behaviour analysis · Automated CSV logging
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─── Feature cards ────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4, gap="medium")

cards = [
    ("📷", "Live Attendance",     "Real-time webcam face recognition + YOLO behaviour tracking",   "#818cf8"),
    ("👤", "Register Student",   "Add students via live camera snapshot or bulk image upload",     "#a78bfa"),
    ("📋", "Attendance Records", "Browse, filter by date, and download the attendance CSV",        "#60a5fa"),
    ("📊", "Session Summary",    "Pie charts, bar graphs, and a violation screenshot gallery",      "#34d399"),
]

for col, (icon, title, desc, accent) in zip([c1, c2, c3, c4], cards):
    with col:
        st.markdown(
            f"""
            <div class="feature-card" style="border-color:{accent}44;">
                <div class="feature-icon">{icon}</div>
                <div class="feature-title" style="color:{accent};">{title}</div>
                <div class="feature-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ─── System status ────────────────────────────────────────────────────────────
st.markdown("### 🔍 System Status")

s1, s2, s3, s4 = st.columns(4)

with s1:
    students_dir = "students"
    count = 0
    if os.path.isdir(students_dir):
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        count = sum(1 for f in os.listdir(students_dir) if f.lower().endswith(exts))
    st.metric("👥 Registered Students", count)

with s2:
    csv_ok = os.path.exists("attendance.csv")
    st.metric("📄 Attendance File", "Found" if csv_ok else "Not created yet")

with s3:
    violations_dir = "violations"
    v_count = 0
    if os.path.isdir(violations_dir):
        v_count = sum(1 for f in os.listdir(violations_dir) if f.endswith(".jpg"))
    st.metric("🚫 Violations Saved", v_count)

with s4:
    # Quick library check
    lib_ok = True
    missing = []
    for lib in ["ultralytics", "cv2"]:
        try:
            __import__(lib)
        except ImportError:
            lib_ok = False
            missing.append(lib)
    label = "✅ Ready" if lib_ok else f"❌ Missing: {', '.join(missing)}"
    st.metric("📦 Core Libraries", label)

# ─── Quick start guide ────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("🚀 Quick Start Guide", expanded=False):
    st.markdown(
        """
        **Step 1 — Install dependencies**
        ```bash
        pip install -r requirements.txt
        ```
        > ⚠️ On Windows, install `dlib` via a pre-built wheel before `face-recognition`.
        > See `requirements.txt` for instructions.

        **Step 2 — Register students**
        - Go to **👤 Register Student** in the sidebar
        - Use the **Camera** tab to snap a live photo, or the **Upload** tab for existing images

        **Step 3 — Run live attendance**
        - Go to **📷 Live Attendance**
        - Check **▶ Start Camera** — the system recognises students and logs behaviour in real-time

        **Step 4 — View reports**
        - **📋 Attendance Records** — sortable CSV table, date filter, CSV export
        - **📊 Session Summary** — attentiveness pie-chart, per-student bar chart, violations gallery
        """
    )

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align:center; color:#333366; font-size:0.75rem; margin-top:2rem;">
        AI Smart Attendance System &nbsp;|&nbsp; Powered by OpenCV + YOLOv8 + Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
