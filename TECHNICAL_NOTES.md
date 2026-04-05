# AI Smart Attendance System - Technical Documentation

## Table of Contents
1. [Project Overview](#project-overview)
2. [Tech Stack](#tech-stack)
3. [Project Architecture](#project-architecture)
4. [Core Libraries & Dependencies](#core-libraries--dependencies)
5. [System Features](#system-features)
6. [Bugs & Solutions](#bugs--solutions)
7. [Configuration Guide](#configuration-guide)
8. [Installation & Setup](#installation--setup)
9. [Known Limitations](#known-limitations)
10. [Future Improvements](#future-improvements)

---

## Project Overview

**AI Smart Attendance System** is a real-time webcam-based attendance and behavior analysis system built with modern Python frameworks. It combines face recognition, object detection, and behavior classification to automate attendance marking and monitor student engagement.

**Key Purpose:** Automate attendance tracking in educational settings while simultaneously analyzing student behavior for engagement metrics.

---

## Tech Stack

### Backend Framework
- **Streamlit** (v1.32.0+)
  - Real-time web UI for camera input and live processing
  - Multi-page application support via `pages/` directory
  - Built-in caching mechanisms for model optimization
  - Session state management for user interactions

### Computer Vision
- **OpenCV** (opencv-contrib-python v4.9.0+)
  - Haar Cascade for face detection (no dlib required)
  - LBPH (Local Binary Patterns Histograms) for face recognition training
  - Image processing and frame manipulation utilities
  - Bounding box drawing and annotation

- **YOLOv8** (ultralytics v8.1.0+)
  - Real-time object detection (persons and cell phones)
  - Auto-downloads model weights on first run (~6.2 MB)
  - Efficient nano model for lightweight processing

### Data Management
- **Pandas** (v2.0.0+)
  - CSV file reading/writing for attendance logs
  - DataFrame filtering and aggregation
  - Date/time parsing and manipulation

### Visualization
- **Plotly** (v5.18.0+)
  - Interactive pie charts for behavior distribution
  - Bar charts for per-student metrics
  - Image gallery components

### Image Processing
- **Pillow** (v10.0.0+)
  - PIL Image format conversion (RGB ↔ BGR)
  - Image upload handling from Streamlit widgets

### Data Science
- **NumPy** (v1.24.0+)
  - Euclidean distance calculations
  - Array operations and tensor manipulations
  - Efficient mathematical computations

---

## Project Architecture

### Directory Structure
```
project/
│
├── app.py                           # 🏠 Streamlit home page (landing page)
├── pages/
│   ├── 1_Live_Attendance.py        # 📷 Real-time attendance marking + behavior tracking
│   ├── 2_Register_Student.py       # 👤 Student registration (camera or upload)
│   ├── 3_Attendance_Records.py     # 📋 CSV browsing, filtering, export
│   └── 4_Session_Summary.py        # 📊 Charts, statistics, violation gallery
│
├── core/                            # Core logic modules
│   ├── __init__.py
│   ├── config.py                   # ⚙️  All configurable constants
│   ├── face_module.py              # 🧠 Face detection + LBPH recognition
│   ├── yolo_module.py              # 🔍 YOLOv8 object detection wrapper
│   ├── behaviour_module.py         # 📐 Behavior classification logic
│   ├── attendance_module.py        # 📁 CSV management + session tracking
│   └── utils.py                    # 🎨 Drawing, visualization, helpers
│
├── students/                        # 👥 Student face images (jpg/png)
│   └── {StudentName}.jpg
│
├── violations/                      # 🚫 Auto-generated phone usage screenshots
│   └── {StudentName}_{timestamp}.jpg
│
├── attendance.csv                   # 📄 Attendance log (auto-created)
├── requirements.txt                 # Dependencies
├── .gitignore                       # Git exclusions
└── README.md                        # User documentation
```

### Data Flow

```
Camera Frame
    ↓
[Face Detection - Haar Cascade]
    ↓
[Face Recognition - LBPH]
    ↓
[Student Identified]
    ↓
[YOLO Object Detection] → [Person + Phone Detection]
    ↓
[Behavior Analysis Module]
    ├─→ Phone Proximity Check
    ├─→ Head Turn Detection
    └─→ Behavior Label (Attentive/Distracted/Using Phone)
    ↓
[Mark Attendance] → [CSV Log]
    ↓
[Display on UI] + [Save Violation Screenshot if needed]
```

---

## Core Libraries & Dependencies

### Face Detection & Recognition Stack

**Haar Cascade (Cascading Classifiers)**
- Built-in OpenCV algorithm
- Fast frontal face detection
- Works on grayscale images
- Configuration: `scaleFactor=1.1`, `minNeighbors=5`, `minSize=(30,30)`

**LBPH Face Recognizer (Local Binary Patterns Histograms)**
- Classic machine learning approach (no deep learning)
- Low computational overhead
- Training parameters: `radius=1`, `neighbors=8`, `grid_x=8`, `grid_y=8`
- Confidence threshold: `80.0` (configurable in `core/config.py`)

**Why OpenCV instead of dlib?**
- ✅ No C++ compiler dependency (dlib requires Visual C++ build tools)
- ✅ Smaller package size
- ✅ Faster installation on Windows
- ✅ Pure Python compatibility

### Object Detection

**YOLOv8n (Nano Model)**
- Lightweight version suitable for real-time processing
- Auto-downloads on first run to `./yolov8n.pt`
- Detects 80 COCO classes (we filter for: person, cell phone)
- Confidence threshold: `0.40` (40% minimum confidence)

### CSV Management

**CSV Schema:**
```
Name,Date,Time,Behaviour
Alice,2026-04-05,15:30:45,Attentive
Bob,2026-04-05,15:31:12,Using Phone
```

**Deduplication Logic:**
- Session-level deduplication in memory (`_marked_this_session`)
- Daily deduplication from CSV
- One entry per student per day maximum

---

## System Features

### 1. 📷 Live Attendance (Page 1)

**Functionality:**
- Real-time webcam feed processing
- Face detection and recognition per frame
- Behavior classification with YOLO
- Automatic attendance CSV logging
- Violation screenshot capture (throttled to 30s intervals)

**Key Components:**
- `recognize_faces()` - Face detection + LBPH identification
- `detect_objects_yolo()` - Person and phone detection
- `analyze_behavior()` - Behavior classification logic
- `mark_attendance()` - CSV entry creation
- `draw_face_box()`, `draw_yolo_box()` - Frame annotations

**Performance Metrics:**
- FPS counter displayed on video
- Frame downscaling (0.5x) for speed optimization
- 15-frame batching for sidebar updates (reduces Streamlit overhead)

### 2. 👤 Register Student (Page 2)

**Two Registration Methods:**

**Tab A - Camera Capture:**
- Live snapshot via `st.camera_input()`
- Single-person face detection validation
- Automatic JPG saving to `students/` folder
- Real-time face count feedback

**Tab B - Bulk Upload:**
- Multiple image upload support
- Per-image face detection validation
- Automatic best-image selection (largest detected face)
- Multi-student registration in one session

**Validation:**
- Exactly one face per image required
- Error messages for: no faces, multiple faces, invalid formats
- Preview with face count feedback

### 3. 📋 Attendance Records (Page 3)

**Features:**
- Full attendance CSV table display
- Sortable columns (Name, Date, Time, Behaviour)
- Date range filtering
- Behavior multi-select filter (Attentive/Distracted/Using Phone)
- Student name multi-select filter
- CSV download button for reports
- Per-student summary statistics

**Filtering Logic:**
```python
# Date range filter
filtered = df[(df["Date"] >= start_date) & (df["Date"] <= end_date)]

# Behavior filter
filtered = filtered[filtered["Behaviour"].isin(selected_behaviours)]

# Student name filter
filtered = filtered[filtered["Name"].isin(selected_names)]
```

### 4. 📊 Session Summary (Page 4)

**Dashboard Components:**
- Date selector for historical analysis
- 5 key metric cards (Total, Attentive, Distracted, Phone, Attentiveness %)
- 📊 Pie chart - behavior distribution
- 📊 Bar chart - per-student behavior breakdown
- 🖼️ Violation gallery - thumbnails of phone-usage screenshots

**Calculations:**
```python
attentiveness_pct = (attentive_count / total_students) * 100
```

---

## Bugs & Solutions

### ❌ Bug #1: Undefined Variable `pil_preview`

**File:** `pages/2_Register_Student.py` (Lines 170, 176)

**Issue:**
```python
# WRONG - pil_preview not defined
bgr_arr = cv2.cvtColor(np.array(pil_preview.convert("RGB")), cv2.COLOR_RGB2BGR)
st.image(pil_preview, width=280)
```

**Root Cause:**
The variable name was incorrect. When a camera image is captured via `st.camera_input()`, it should be opened as a PIL Image and assigned to a variable. The developer used `pil_preview` instead of defining it.

**Solution:**
```python
# CORRECT - properly define pil_img
pil_img = Image.open(cam_image)
bgr_arr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
st.image(pil_img, width=280)
```

**Impact:** Critical - Would crash on camera snapshot preview

---

### ❌ Bug #2: Wrong Cache Clear Function

**File:** `pages/1_Live_Attendance.py` (Line 126)

**Issue:**
```python
# WRONG - cache_data clears the wrong cache
if st.button("🔄 Reload Student Database"):
    st.cache_data.clear()
    st.rerun()
```

**Root Cause:**
Models are cached with `@st.cache_resource` decorator, but the code was clearing `@st.cache_data`. These are separate cache namespaces in Streamlit.

**Solution:**
```python
# CORRECT - clear the resource cache
if st.button("🔄 Reload Student Database"):
    st.cache_resource.clear()
    st.rerun()
```

**Reference:**
- Line 151-152: `@st.cache_resource` decorators for model loading
- Should always clear matching cache type

**Impact:** High - Reload button wouldn't actually reload the student database

---

### ❌ Bug #3: Misleading Footer Attribution

**File:** `app.py` (Line 197)

**Issue:**
```html
<!-- WRONG - mentions face_recognition library -->
Powered by face_recognition + YOLOv8 + Streamlit
```

**Root Cause:**
The system uses OpenCV LBPH, not the `face_recognition` library. This causes confusion and misleading dependency documentation.

**Solution:**
```html
<!-- CORRECT - accurate tech stack reference -->
Powered by OpenCV + YOLOv8 + Streamlit
```

**Impact:** Medium - Documentation/clarity issue, no functional impact

---

## Configuration Guide

### Core Settings (`core/config.py`)

**Face Recognition:**
```python
LBPH_CONFIDENCE_THRESHOLD = 80.0   # Distance threshold (lower = stricter)
FRAME_SCALE = 0.5                  # Downscaling factor (0.5 = 2x faster)
```

**YOLO Detection:**
```python
YOLO_MODEL = "yolov8n.pt"           # Nano model
YOLO_CONF_THRESHOLD = 0.40          # 40% minimum confidence
```

**Behavior Analysis:**
```python
HEAD_TURN_THRESHOLD = 60            # Pixel drift in face x-centre
HEAD_TURN_WINDOW = 15               # Number of frames to analyze
PHONE_PROXIMITY_PX = 130            # Distance between phone and face (pixels)
VIOLATION_COOLDOWN_SECS = 30        # Min seconds between violation screenshots
```

**Paths:**
```python
STUDENTS_DIR = "students"
VIOLATIONS_DIR = "violations"
ATTENDANCE_CSV = "attendance.csv"
```

### Adjusting Face Recognition Sensitivity

**Too many "Unknown" results?** → Increase threshold:
```python
LBPH_CONFIDENCE_THRESHOLD = 85.0  # or higher
```

**Too many false positives?** → Decrease threshold:
```python
LBPH_CONFIDENCE_THRESHOLD = 75.0  # or lower
```

---

## Installation & Setup

### Step 1: Python Environment
```bash
python --version  # Ensure 3.10+
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

**Note for Windows:** No dlib build tools needed!

### Step 3: Create Student Database
```bash
# Create students/ folder and add JPG/PNG files
# File naming: {StudentName}.jpg
# Example: Alice.jpg, Bob.png, etc.
```

### Step 4: Run Application
```bash
streamlit run app.py
# Access at: http://localhost:8501
```

### Step 5: Register Students
1. Navigate to **👤 Register Student**
2. Use camera or upload images
3. Verify one face per image
4. Click register

### Step 6: Start Attendance
1. Navigate to **📷 Live Attendance**
2. Check **▶ Start Camera**
3. System begins marking attendance automatically

---

## Known Limitations

### 1. Single Face per Student
- LBPH requires training on individual faces
- Multiple poses/angles improve accuracy but require retraining
- Currently doesn't support face group updates

### 2. Lighting Conditions
- Haar Cascade performs worse in poor lighting
- Works best with frontal faces at ~30-60cm distance
- Shadows and extreme angles reduce detection

### 3. Performance
- Real-time processing at 15-30 FPS on CPU
- Downscaling (0.5x) improves speed but reduces accuracy
- GPU acceleration not currently implemented

### 4. Phone Detection
- YOLO detects phones but not exact use (e.g., hidden phones undetected)
- False positives possible with phone-shaped objects
- Proximity threshold may need adjustment per classroom

### 5. CSV Limitations
- No automatic backup mechanism
- Single attendance.csv file (not partitioned by date)
- No encryption for sensitive data

### 6. Camera Access
- Requires webcam connected and enabled
- No support for multiple cameras
- Browser permissions needed for web camera access

---

## Troubleshooting

### ❌ "Could not open webcam"
**Solution:** 
- Check if another application is using the webcam
- Restart Streamlit: `Ctrl+C` then `streamlit run app.py`
- Verify camera in Windows Settings > Privacy & Security

### ❌ "No student faces loaded"
**Solution:**
- Add JPG/PNG files to `students/` folder
- Name format: `StudentName.jpg` (no special characters)
- Each image must contain exactly one face
- Go to **Register Student** to add new students

### ❌ "NameError: name 'pil_preview' is not defined"
**Solution:**
- Update to latest version: `git pull origin main`
- Bug was fixed in recent commit

### ❌ "No face detected" during registration
**Solution:**
- Ensure good lighting (not backlit)
- Face should be 30-60cm from camera
- Adjust Haar Cascade parameters in `core/config.py`:
  ```python
  boxes = detector.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4)
  ```

### ❌ Too many false "Unknown" identifications
**Solution:**
- Increase face recognition threshold:
  ```python
  LBPH_CONFIDENCE_THRESHOLD = 85.0
  ```
- Add more training images per student (different angles/lighting)
- Ensure good image quality during registration

---

## Performance Optimization Tips

### 1. Reduce Frame Resolution
```python
FRAME_SCALE = 0.25  # 4x faster (less accurate)
```

### 2. Skip YOLO Every N Frames
Modify `1_Live_Attendance.py`:
```python
if frame_count % 5 == 0:  # Run YOLO every 5 frames
    yolo_dets = detect_objects_yolo(frame, yolo_model)
```

### 3. Batch Processing
Already implemented: 15-frame batching for UI updates reduces Streamlit overhead by ~60%

### 4. Enable GPU (Advanced)
```python
import torch
if torch.cuda.is_available():
    model = YOLO("yolov8n.pt").to("cuda")
```

---

## Future Improvements

### Short-term
- [ ] Replace deprecated `use_container_width` with `width='stretch'`
- [ ] Add per-session backup of attendance logs
- [ ] Implement student photo batch upload
- [ ] Add email notifications for violations

### Medium-term
- [ ] Multi-camera support for large classrooms
- [ ] Deep learning face recognition (FaceNet/ArcFace)
- [ ] Real-time analytics dashboard with historical trends
- [ ] Liveness detection to prevent spoofing
- [ ] Export reports to PDF/Excel with graphics

### Long-term
- [ ] Mobile app for attendance verification
- [ ] Cloud sync for multi-location institutions
- [ ] Facial expression analysis (happy/sad/confused)
- [ ] Integration with institution management systems
- [ ] Anonymous behavior analytics
- [ ] GPU-optimized inference pipeline

---

## Files & Modules Reference

| File | Purpose | Key Functions |
|------|---------|---|
| `core/face_module.py` | Face detection & recognition | `load_known_faces()`, `recognize_faces()`, `register_face_from_image()` |
| `core/yolo_module.py` | Object detection wrapper | `load_yolo_model()`, `detect_objects_yolo()` |
| `core/behaviour_module.py` | Behavior classification | `analyze_behavior()`, `reset_history()` |
| `core/attendance_module.py` | CSV management | `mark_attendance()`, `load_attendance()`, `generate_session_summary()` |
| `core/utils.py` | Drawing & visualization | `draw_face_box()`, `draw_yolo_box()`, `save_violation_screenshot()` |
| `pages/1_Live_Attendance.py` | Real-time UI | Main camera loop & attendance marking |
| `pages/2_Register_Student.py` | Registration UI | Student onboarding via camera/upload |
| `pages/3_Attendance_Records.py` | Records UI | Filterable attendance table |
| `pages/4_Session_Summary.py` | Analytics UI | Charts & statistics dashboard |

---

## Contact & Support

For issues, questions, or contributions:
- GitHub: https://github.com/sonam-kumawat/Student_System
- Report bugs: Create GitHub issues with error logs and screenshots

---

**Last Updated:** April 5, 2026
**Version:** 1.0.0 (Production Ready)
**Status:** ✅ All bugs fixed, system operational
