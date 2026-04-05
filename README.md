# AI Smart Attendance System 🎓

A real-time webcam-based attendance and behaviour analysis system built with:
**Face Recognition · YOLOv8 · Streamlit**

---

## 📁 Folder Structure

```
project/
│
├── app.py                         # 🏠 Streamlit home page
├── pages/
│   ├── 1_Live_Attendance.py       # 📷 Real-time attendance
│   ├── 2_Register_Student.py      # 👤 Register via camera or upload
│   ├── 3_Attendance_Records.py    # 📋 Browse & export CSV
│   └── 4_Session_Summary.py       # 📊 Charts & violation gallery
│
├── core/
│   ├── config.py                  # ⚙️  All tuneable constants
│   ├── face_module.py             # 🧠 Face loading, encoding, recognition
│   ├── yolo_module.py             # 🔍 YOLOv8 object detection
│   ├── behaviour_module.py        # 📐 Behaviour classification logic
│   ├── attendance_module.py       # 📁 CSV read / write / summary
│   └── utils.py                   # 🎨 Drawing helpers + screenshots
│
├── students/                      # 👥 Student face images (add yours here)
│   └── Alice.jpg
│   └── Bob.png
│
├── violations/                    # 🚫 Phone-usage screenshots (auto-created)
├── attendance.csv                 # 📄 Auto-created on first mark
├── requirements.txt
└── README.md
```

---

## ⚡ Installation

### Step 1 — Install Python 3.10+
Download from https://python.org

### Step 2 — Install Visual C++ Build Tools (Windows only)
Required for `dlib` (face recognition engine).
Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/

### Step 3 — Install dlib (Windows — use pre-built wheel)
```bash
pip install cmake
# Then download the correct .whl from:
# https://github.com/z-mahmud22/Dlib_Windows_Python3.x
# Example for Python 3.10:
pip install dlib-19.24.1-cp310-cp310-win_amd64.whl
```

### Step 4 — Install all dependencies
```bash
pip install -r requirements.txt
```

> **macOS / Linux**: `dlib` builds from source automatically:
> ```bash
> pip install -r requirements.txt
> ```

### Step 5 — YOLOv8 model (auto-download)
No manual action needed. On first run, `yolov8n.pt` (~6 MB) downloads
automatically from Ultralytics.

---

## 🚀 Running the App

```bash
# From the project root directory:
streamlit run app.py
```

The app opens in your browser at **http://localhost:8501**

---

## 👤 Adding Students

### Method A — Via the App (Recommended)
1. Open **👤 Register Student** in the sidebar
2. **Camera tab**: Enter name → snap photo → Register
3. **Upload tab**: Enter name → upload JPG/PNG → Register

### Method B — Manual (Bulk)
1. Name image files as the student's name: `Alice.jpg`, `Bob.png`
2. Place them in the `students/` folder
3. The system loads them automatically on the next camera session

> **Tip**: One clear, front-facing, well-lit photo per student is sufficient.

---

## 🎯 Behaviour Logic

| Behaviour    | Trigger                                          |
|-------------|--------------------------------------------------|
| ✅ Attentive  | Face detected and x-position stable              |
| ⚠️ Distracted | Face x-centre drifts > 60 px over 15 frames     |
| 🚫 Using Phone| Phone detected within 130 px of face bbox centre |
| ❓ Absent     | No face detected in frame                        |

---

## 📄 Sample `attendance.csv`

```csv
Name,Date,Time,Behaviour
Alice,2026-04-05,11:05:23,Attentive
Bob,2026-04-05,11:06:01,Distracted
Charlie,2026-04-05,11:07:45,Using Phone
```

---

## ⚙️ Configuration (`core/config.py`)

| Constant              | Default | Description                              |
|-----------------------|---------|------------------------------------------|
| `FACE_TOLERANCE`      | 0.50    | Recognition strictness (lower = stricter)|
| `FRAME_SCALE`         | 0.5     | Downscale factor for speed               |
| `YOLO_CONF_THRESHOLD` | 0.40    | Minimum YOLO confidence                  |
| `HEAD_TURN_THRESHOLD` | 60 px   | X-drift to trigger "Distracted"          |
| `HEAD_TURN_WINDOW`    | 15 fr   | Rolling frames for head-turn detection   |
| `PHONE_PROXIMITY_PX`  | 130 px  | Max face↔phone distance                  |
| `VIOLATION_COOLDOWN_SECS` | 30  | Seconds between violation screenshots    |

---

## 🔧 Troubleshooting

| Issue                         | Fix                                                        |
|-------------------------------|------------------------------------------------------------|
| `ImportError: face_recognition` | Install dlib wheel first (see Step 3)                |
| Webcam not opening            | Check `cv2.VideoCapture(0)` index; try `1` or `2`          |
| Face not recognised           | Lower `FACE_TOLERANCE` to 0.45; use a clearer photo        |
| YOLO model not found          | Ensure internet connection on first run                    |
| "Multiple faces" error        | Use a single-person photo for registration                 |
| Slow frame rate               | Reduce `FRAME_SCALE` to 0.25 in `config.py`               |
