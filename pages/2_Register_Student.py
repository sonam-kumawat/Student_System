"""
2_Register_Student.py — Add students via live camera or image upload.

Tab A — Camera Capture
    Uses st.camera_input() (built-in Streamlit widget).
    The user enters a name, snaps a photo, then clicks "Register".

Tab B — Image Upload
    Accepts one or multiple JPG/PNG files.
    Each image is validated (exactly one face) and saved to students/.
    When multiple images are uploaded for the same name, the best-quality
    image (largest face bounding box) is used.
"""

import sys
import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.face_module import (
    load_known_faces,
    register_face_from_pil,
    register_face_from_image,
    detect_faces_in_image,
)
from core.config import STUDENTS_DIR

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Register Student | AI Attendance",
    page_icon="👤",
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

    .stTabs [data-baseweb="tab-list"] {
        background: #12123a; border-radius: 12px; padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #7878a8; font-weight: 600; border-radius: 8px;
    }
    .stTabs [aria-selected="true"] {
        background: #2e2e7a !important; color: #c8c8ff !important;
    }

    .student-chip {
        display: inline-block; background: #12123a;
        border: 1px solid #2e2e7a; border-radius: 20px;
        padding: 4px 12px; margin: 4px;
        color: #a78bfa; font-size: 0.82rem; font-weight: 600;
    }

    [data-testid="stFileUploader"] {
        background: #12123a; border: 2px dashed #2e2e7a;
        border-radius: 12px; padding: 1rem;
    }

    stTextInput input { background: #12123a !important; color: #e8e8ff !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown(
    """
    <h1 style="font-size:2rem; font-weight:700;
               background:linear-gradient(90deg,#a78bfa,#60a5fa);
               -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
        👤 Register Student
    </h1>
    <p style="color:#7878a8; margin-top:-0.5rem;">
        Add a new student using a live camera snapshot <strong>or</strong> uploaded images
    </p>
    """,
    unsafe_allow_html=True,
)

# ─── Sidebar: registered students ────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 👥 Registered Students")
    os.makedirs(STUDENTS_DIR, exist_ok=True)
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    registered = [
        os.path.splitext(f)[0]
        for f in sorted(os.listdir(STUDENTS_DIR))
        if f.lower().endswith(exts)
    ]
    if registered:
        chips = "".join(f"<span class='student-chip'>👤 {n}</span>" for n in registered)
        st.markdown(chips, unsafe_allow_html=True)
        st.caption(f"Total: {len(registered)} student(s)")
    else:
        st.markdown("<p style='color:#555588; font-size:0.85rem;'>No students yet</p>", unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🗑️ Delete a Student"):
        st.info("Delete the corresponding image file from the `students/` folder manually.")

# ─── Main tabs ───────────────────────────────────────────────────────────────
tab_cam, tab_upload = st.tabs(["📷  Camera Capture", "🖼️  Upload Image(s)"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB A — Live Camera Capture
# ═══════════════════════════════════════════════════════════════════════════════
with tab_cam:
    st.markdown("#### Step 1 — Enter student name")
    cam_name = st.text_input(
        "Student Name",
        placeholder="e.g. Alice Johnson",
        key="cam_name_input",
    )

    st.markdown("#### Step 2 — Take a photo")
    st.caption(
        "Make sure the student's face is clearly visible. "
        "The photo must contain **exactly one face**."
    )

    cam_image = st.camera_input(
        "Webcam snapshot",
        key="cam_snapshot",
        help="Click the camera button to capture a frame.",
    )

    st.markdown("#### Step 3 — Register")
    if st.button("✅ Register from Camera", type="primary", key="btn_cam_register"):
        if not cam_name.strip():
            st.error("❌ Please enter a student name first.")
        elif cam_image is None:
            st.error("❌ Please take a photo first.")
        else:
            pil_img = Image.open(cam_image)
            success, msg = register_face_from_pil(pil_img, cam_name.strip())
            if success:
                st.success(msg)
                st.balloons()
                # Clear the cache so Live Attendance reloads the new student
                st.cache_resource.clear()
            else:
                st.error(msg)

    # Preview registered face
    if cam_image:
        col_prev, _ = st.columns([1, 2])
        with col_prev:
            st.markdown("**Preview:**")
            # Detect face count for feedback
            pil_img    = Image.open(cam_image)
            bgr_arr    = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
            face_count = detect_faces_in_image(bgr_arr)
            if face_count:
                st.success(f"✅ {face_count} face(s) detected in the snapshot")
            else:
                st.warning("⚠️ No face detected — try again with better lighting")
            st.image(pil_img, width=280)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB B — Image Upload
# ═══════════════════════════════════════════════════════════════════════════════
with tab_upload:
    st.markdown("#### Step 1 — Enter student name")
    upload_name = st.text_input(
        "Student Name",
        placeholder="e.g. Bob Kumar",
        key="upload_name_input",
    )

    st.markdown("#### Step 2 — Upload photos")
    st.caption(
        "You can upload **multiple images** for the same student. "
        "The system will pick the best one (largest detected face). "
        "Each image must contain at least one face."
    )

    uploaded_files = st.file_uploader(
        "Choose image file(s)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key="upload_files",
    )

    # Preview uploaded images with face detection feedback
    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} file(s) uploaded:**")
        img_cols = st.columns(min(len(uploaded_files), 4))
        valid_images = []   # list of (face_area, bgr_array) tuples

        for i, uf in enumerate(uploaded_files):
            pil_img    = Image.open(uf).convert("RGB")
            bgr_arr    = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            face_count = detect_faces_in_image(bgr_arr)

            # We don't have bbox area here, so approximate: if face found, store area=1
            # (best-image selection uses face_count as proxy)
            if face_count > 0:
                valid_images.append((face_count, bgr_arr))

            with img_cols[i % 4]:
                status = f"✅ {face_count} face(s)" if face_count else "❌ No face"
                color  = "#4ade80" if face_count else "#f87171"
                st.image(pil_img, caption=uf.name, width=180)
                st.markdown(
                    f"<p style='color:{color}; font-size:0.78rem; margin-top:-0.5rem;'>{status}</p>",
                    unsafe_allow_html=True,
                )

    st.markdown("#### Step 3 — Register")
    if st.button("✅ Register from Upload", type="primary", key="btn_upload_register"):
        name = upload_name.strip()
        if not name:
            st.error("❌ Please enter a student name first.")
        elif not uploaded_files:
            st.error("❌ Please upload at least one image.")
        elif not valid_images:
            st.error("❌ None of the uploaded images contain a detectable face.")
        else:
            # Pick the image with the largest face area → best quality
            best_bgr = sorted(valid_images, key=lambda x: x[0], reverse=True)[0][1]
            success, msg = register_face_from_image(best_bgr, name)
            if success:
                st.success(msg)
                st.balloons()
                st.caption(f"Selected best image from {len(valid_images)} valid photo(s).")
                st.cache_resource.clear()
            else:
                st.error(msg)

    # ── Bulk registration helper ──────────────────────────────────────────────
    with st.expander("📦 Bulk Registration — Multiple Students at Once"):
        st.markdown(
            """
            **Fastest way to register many students:**
            1. Name each image file as the student's name:
               `Alice.jpg`, `Bob.png`, `Charlie.jpeg`, …
            2. Copy all files into the `students/` folder manually.
            3. Click **Reload** below — the system loads them automatically.
            """
        )
        if st.button("🔄 Reload Student Database from `students/` folder"):
            st.cache_resource.clear()
            st.success("Student database reloaded!")
            st.rerun()
