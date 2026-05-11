# 🚦 Smart Traffic Enforcement System
### Production-Grade AI Pipeline · YOLOv8 · ByteTrack · EasyOCR · Streamlit

---

## 📁 Folder Structure

```
smart_traffic_enforcement/
│
├── app.py                          # Streamlit dashboard (entry point)
│
├── src/
│   ├── __init__.py
│   ├── inference_engine.py         # 3-model pipeline + multi-threading
│   └── database_manager.py         # SQLite CRUD + export
│
├── utils/
│   ├── __init__.py
│   └── image_utils.py              # Night-mode CLAHE, crop helpers, drawing
│
├── config/
│   ├── __init__.py
│   └── settings.py                 # All tunable parameters in one place
│
├── models/                         # Place your .pt weight files here
│   ├── yolov8n.pt                  # Auto-downloaded on first run
│   ├── lpr_yolov8.pt               # Custom LP detection model
│   └── seatbelt_yolov8.pt          # Custom seatbelt detection model
│
├── data/
│   ├── db/
│   │   └── traffic.db              # SQLite database (auto-created)
│   └── violations_img/             # Cropped violation snapshots
│
├── reports/                        # CSV / PDF exports land here
│
└── requirements.txt
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add model weights
| File | Download / Source |
|---|---|
| `models/yolov8n.pt` | Auto-downloaded by Ultralytics on first run |
| `models/lpr_yolov8.pt` | Train on [UFPR-ALPR dataset](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/) or use a HuggingFace pretrained LP detector |
| `models/seatbelt_yolov8.pt` | Train on a seatbelt dataset or use [this Roboflow example](https://universe.roboflow.com/search?q=seatbelt) |

> **Tip:** For rapid testing, the system falls back to `yolov8n.pt` for all 3 models so you can verify the pipeline immediately.

### 3. Launch the dashboard
```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        STREAMLIT UI                         │
│   Live Feed Tab │ Challan Log Tab │ Analytics Tab           │
└────────────────────────┬────────────────────────────────────┘
                         │  push_frame()
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   INFERENCE ENGINE                          │
│                                                             │
│  Main Thread (UI)        Worker Thread (AI)                 │
│  ┌──────────────┐        ┌─────────────────────────────┐    │
│  │  cv2.read()  │──────▶│ frame_queue (maxsize=8)      │    │
│  │  get_result()│◀──────│                               │    │
│  └──────────────┘        │  ① YOLOv8 Vehicle Detection  │    │
│                          │  ② ByteTrack (track_id)      │    │
│                          │  ③ Zone check (polygon test) │    │
│                          │  ④ SpeedEstimator (px→km/h)  │    │
│                          │  ⑤ LPR (every 3rd frame)     │    │
│                          │  ⑥ Seatbelt (every 5th frame)│    │
│                          │  ⑦ Violation → SQLite + image│    │
│                          └─────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

---

## 🎯 Key Design Decisions

### Event-Driven Inference (Range Zone Triggering)
LPR and Seatbelt models are **only** invoked when a vehicle's centroid enters the Detection Zone polygon. This saves ~70% of GPU compute for wide-area cameras where most of the frame is empty road.

```python
# From inference_engine.py
in_det_zone = point_in_polygon(cx, cy, det_zone)
if in_det_zone and (self._frame_count % LPR_EVERY_N_FRAMES == 0):
    plate, _ = self.lpr.run(vehicle_crop)
```

### Frame Skipping
| Model | Every N Frames | Rationale |
|---|---|---|
| YOLOv8 Vehicle | Every frame | Needed for continuous tracking |
| LPR | Every 3rd frame | Plate text is stable for 0.5–2s |
| Seatbelt | Every 5th frame | Slow-changing, high compute cost |

### Thread Safety
- **Producer** (main thread): reads raw frames via `cv2.VideoCapture`
- **Consumer** (worker thread): runs all YOLO inference
- **Communication**: two `queue.Queue` instances with `maxsize` to prevent memory bloat
- **Database**: uses `threading.Lock` + WAL mode SQLite for concurrent read/write

---

## 🌙 Night Mode / Low-Light Handling

The system implements a **3-stage adaptive pipeline** in `utils/image_utils.py`:

### Stage 1 — Auto-detection
```python
def is_low_light(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray.mean() < NIGHT_BRIGHTNESS_THRESH   # default: 60
```
A frame's mean brightness below 60 (out of 255) triggers enhancement.

### Stage 2 — Gamma Lift (shadow recovery)
```python
def gamma_correction(frame, gamma=1.4):
    # Fast LUT-based brightening of shadow regions
```
Raises mid-tones without blowing out highlights. Applied first so CLAHE has more information to work with.

### Stage 3 — CLAHE (Contrast Limited Adaptive Histogram Equalization)
```python
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
# Applied to L-channel of LAB color space → preserves hue
```

**Why CLAHE over plain histogram equalization?**

| Method | Pro | Con |
|---|---|---|
| `cv2.equalizeHist` | Fastest (single LUT) | Global — amplifies noise, washes out well-lit areas |
| **CLAHE** | Local tiles → preserves regional contrast | Slightly slower |
| Deep enhancement (Zero-DCE etc.) | Best quality | Requires GPU + separate model |

**Recommended for production:**
- Mount cameras with IR illuminators (850nm) for true zero-lux capability
- Combine CLAHE with `fastNlMeansDenoisingColored` (enabled in code, commented out for speed)
- Tune `CLAHE_CLIP_LIMIT` (2.0–4.0) and `NIGHT_BRIGHTNESS_THRESH` (50–80) per deployment site

---

## 🗄️ Database Schema

```sql
CREATE TABLE violations (
    violation_id    TEXT PRIMARY KEY,   -- e.g. VIO-20240915143022-A3B7F1
    vehicle_type    TEXT,               -- car / truck / motorcycle / bus
    plate_text      TEXT,               -- OCR result
    speed_kmh       REAL,               -- estimated speed
    seatbelt_status TEXT,               -- 'Worn' | 'Not Worn' | 'Unknown'
    image_path      TEXT,               -- path to saved crop JPEG
    timestamp       TEXT,               -- ISO-8601 datetime
    track_id        INTEGER,            -- ByteTrack persistent ID
    confidence      REAL                -- detection confidence
);
```

---

## 🔧 Calibration Guide

### Speed (pixels → km/h)
```
1. Place two markers on the road exactly D metres apart (e.g. 10 m)
2. Note their pixel positions in the frame → pixel distance P
3. PIXELS_PER_METER = P / D
4. Update in config/settings.py
```

### Zone Polygons
Zones are defined as normalized coordinates `(0.0–1.0, 0.0–1.0)` so they scale with any resolution:
```python
DETECTION_ZONE = [(0.1, 0.3), (0.9, 0.3), (0.95, 0.85), (0.05, 0.85)]
VIOLATION_ZONE = [(0.2, 0.45), (0.8, 0.45), (0.85, 0.80), (0.15, 0.80)]
```
Adjust these four `(x, y)` tuples to match your camera's perspective.

---

## 🚀 Deployment Tips

### GPU Acceleration
```bash
# requirements.txt — uncomment CUDA lines, then:
pip install torch==2.3.0+cu121 torchvision==0.18.0+cu121 \
    --extra-index-url https://download.pytorch.org/whl/cu121
```

### RTSP Stream (IP Camera)
```
# In the Streamlit sidebar, enter:
rtsp://username:password@192.168.1.100:554/stream1
```

### Multiple Cameras
Run one `app.py` instance per camera on different ports:
```bash
streamlit run app.py --server.port 8501   # Camera 1
streamlit run app.py --server.port 8502   # Camera 2
```
All instances share the same SQLite database.

---

## 📦 Model Training Resources

| Task | Dataset | Tool |
|---|---|---|
| License Plate Detection | UFPR-ALPR, OpenALPR, Roboflow LP datasets | `yolo train model=yolov8n.pt data=lp.yaml` |
| Seatbelt Detection | Roboflow Universe "seatbelt" datasets | `yolo train model=yolov8n.pt data=sb.yaml` |
| OCR Fine-tuning | Synthetic LP images (country-specific fonts) | EasyOCR fine-tune guide |

---

*Built with ❤️ using Ultralytics YOLOv8, EasyOCR, Supervision, and Streamlit.*
