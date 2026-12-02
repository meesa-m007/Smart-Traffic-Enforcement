# Technical Requirements Document (TRD)
## Smart Traffic Enforcement System

**Version:** 1.0  
**Date:** December 2026  
**Status:** Active Development  
**Architecture:** Modular, Multi-threaded, Event-Driven Pipeline

---

## 1. System Architecture Overview

### 1.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            STREAMLIT UI (Main Thread)                        │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────────────┐  │
│  │  Live Feed Tab  │  │ Challan Log Tab │  │      Analytics Tab          │  │
│  │  - Video Display│  │ - Data Grid     │  │ - Charts (Plotly/St)        │  │
│  │ - Event Feed    │  │ - Filters       │  │ - Stats Cards               │  │
│  └────────┬────────┘  └────────┬────────┘  └──────────────┬──────────────┘  │
│           │                    │                          │                 │
│           └────────────────────┼──────────────────────────┘                 │
│                                ▼                                             │
│                    ┌───────────────────────┐                                 │
│                    │   Session State       │                                 │
│                    │  - engine: Inference  │                                 │
│                    │  - db: DatabaseManager│                                 │
│                    │  - cap: cv2.VideoCap  │                                 │
│                    │  - running: bool      │                                 │
│                    └───────────┬───────────┘                                 │
└────────────────────────────────┼─────────────────────────────────────────────┘
                                 │ push_frame() / get_result()
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      INFERENCE ENGINE (Worker Thread)                        │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                      _inference_loop()                              │    │
│  │  while running:                                                     │    │
│  │    frame, fps = _frame_q.get()          # Blocking read            │    │
│  │    annotated, events = _process_frame()  # Heavy AI work           │    │
│  │    _result_q.put((annotated, events))   # Non-blocking write       │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                │                                             │
│         ┌──────────────────────┼──────────────────────┐                     │
│         ▼                      ▼                      ▼                     │
│  ┌─────────────┐       ┌─────────────┐       ┌─────────────┐               │
│  │   Vehicle   │       │    LPR      │       │  Seatbelt   │               │
│  │  Detection  │       │  Processor  │       │  Detector   │               │
│  │  (YOLOv8 +  │       │ (YOLO +     │       │  (YOLO)     │               │
│  │   ByteTrack)│       │  EasyOCR)   │       │             │               │
│  └──────┬──────┘       └──────┬──────┘       └──────┬──────┘               │
│         │                     │                     │                       │
│         └─────────────────────┼─────────────────────┘                       │
│                               ▼                                             │
│                    ┌─────────────────────┐                                  │
│                    │   SpeedEstimator    │                                  │
│                    │  (centroid history) │                                  │
│                    └──────────┬──────────┘                                  │
│                               ▼                                             │
│                    ┌─────────────────────┐                                  │
│                    │  DatabaseManager    │                                  │
│                    │  (SQLite + WAL)     │                                  │
│                    └─────────────────────┘                                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Component Interaction Diagram

```
Main Thread (UI)                    Worker Thread (AI)
┌─────────────────┐                 ┌─────────────────┐
│ cv2.VideoCapture│                 │                 │
│     .read()     │                 │                 │
└────────┬────────┘                 │                 │
         │                          │                 │
         │ push_frame(frame, fps)   │                 │
         ├─────────────────────────▶│ _frame_q (max=8)│
         │                          │                 │
         │                          │  _process_frame()│
         │                          │  ├─ YOLOv8 detect│
         │                          │  ├─ ByteTrack    │
         │                          │  ├─ SpeedEst     │
         │                          │  ├─ LPR (per N)  │
         │                          │  ├─ Seatbelt/M   │
         │                          │  └─ DB insert    │
         │                          │                 │
         │ get_result(timeout)      │                 │
         │◀─────────────────────────┤ _result_q(max=8)│
         │ (annotated, events)      │                 │
         │                          │                 │
         ▼                          ▼                 ▼
   Display Frame              Process Next         Save Violation
   Update UI                  Frame                Image + Record
```

---

## 2. Module Specifications

### 2.1 `app.py` — Streamlit Dashboard (Entry Point)

**Responsibilities:**
- Web UI rendering and user interaction
- Video source management (webcam, RTSP, file, upload)
- Session state management for engine, database, capture
- Real-time frame display with annotated results
- Violation event feed and statistics dashboard
- Data export (CSV/PDF) orchestration

**Key Functions:**
| Function | Signature | Description |
|----------|-----------|-------------|
| `_init_state()` | `() -> None` | Initialize session_state defaults |
| `get_db()` | `() -> DatabaseManager` | Cached singleton DB connection |
| `start_engine(source)` | `(str) -> None` | Initialize InferenceEngine, open VideoCapture |
| `stop_engine()` | `() -> None` | Stop worker thread, release capture |
| `generate_pdf_report(df)` | `(pd.DataFrame) -> bytes` | Create PDF violation report |
| `badge(speed, seatbelt)` | `(float, str) -> str` | HTML violation badge for UI |

**Thread Safety:** UI runs on main thread only; communicates with worker via thread-safe queues.

---

### 2.2 `src/inference_engine.py` — Core AI Pipeline

**Class: `InferenceEngine`**

**Constructor:**
```python
def __init__(self, db: DatabaseManager):
    self.db = db
    self.lpr = LPRProcessor()
    self.seatbelt = SeatbeltDetector()
    self.speed_est = SpeedEstimator()
    self._frame_q = queue.Queue(maxsize=INFERENCE_QUEUE_MAXSIZE)
    self._result_q = queue.Queue(maxsize=INFERENCE_QUEUE_MAXSIZE)
    self._running = False
    self._track_cache = {}  # track_id -> {plate, seatbelt, speed, challan_issued}
```

**Public API:**
| Method | Signature | Description |
|--------|-----------|-------------|
| `start()` | `() -> None` | Launch worker thread (`_inference_loop`) |
| `stop()` | `() -> None` | Signal stop, join thread (5s timeout) |
| `push_frame(frame, fps)` | `(np.ndarray, float) -> bool` | Non-blocking enqueue; returns False if full |
| `get_result(timeout)` | `(float) -> Optional[Tuple]` | Blocking dequeue; returns (annotated, events) |

**Worker Loop (`_inference_loop`):**
```python
def _inference_loop(self):
    self._load_vehicle_model()  # Lazy load YOLO + ByteTrack
    while self._running:
        try:
            frame, fps = self._frame_q.get(timeout=1.0)
        except queue.Empty:
            continue
        try:
            annotated, events = self._process_frame(frame, fps)
            self._result_q.put_nowait((annotated, events))
        except queue.Full:
            pass  # Drop result if UI lagging
        except Exception:
            logger.error(traceback.format_exc())
```

**Frame Processing (`_process_frame`):**
1. **Enhancement** — `enhance_frame()` for low-light (gamma + CLAHE)
2. **Zone Scaling** — Normalized → pixel coordinates via `scale_zone()`
3. **Vehicle Detection** — YOLOv8 predict (classes 2,3,5,7) → `sv.Detections`
4. **Tracking** — `ByteTrack.update_with_detections()` → persistent `track_id`
5. **Per-Vehicle Loop:**
   - Centroid calculation + zone membership test
   - Speed update via `SpeedEstimator.update()`
   - LPR every N frames (if in detection zone)
   - Seatbelt every M frames (if in detection zone)
   - Violation check: in violation zone AND (speeding OR no seatbelt)
   - If violation + not yet challaned: save image, insert DB, emit event
   - Draw bbox + label overlay
6. **Return** annotated frame + events list

**Class: `SpeedEstimator`**
- Tracks centroid history per `track_id` (deque, maxlen=10)
- Computes pixel displacement / time → meters → km/h
- Requires `PIXELS_PER_METER` calibration constant

**Class: `LPRProcessor`**
- Lazy-loads YOLO plate detector + EasyOCR Reader (thread-locked)
- Pipeline: vehicle crop → plate detection → crop plate → enhance → OCR
- Enhancement: grayscale → 2.5× resize → Gaussian blur → Otsu threshold
- Returns `(plate_text, confidence)` or `("UNKNOWN", 0.0)` on failure

**Class: `SeatbeltDetector`**
- Lazy-loads YOLO seatbelt classifier (thread-locked)
- Input: windshield ROI crop (top 45% of vehicle bbox)
- Returns `("Worn"|"Not Worn"|"Unknown", confidence)`

---

### 2.3 `src/database_manager.py` — Data Persistence

**Class: `DatabaseManager`**

**Thread Safety:** Connection-per-thread pattern with global `_lock` for writes.

**Schema:**
```sql
CREATE TABLE violations (
    violation_id    TEXT PRIMARY KEY,  -- VIO-YYYYMMDDHHMMSS-XXXXXX
    vehicle_type    TEXT,              -- car/motorcycle/bus/truck
    plate_text      TEXT,              -- OCR result
    speed_kmh       REAL,              -- Estimated speed
    seatbelt_status TEXT CHECK IN ('Worn','Not Worn','Unknown'),
    image_path      TEXT,              -- Relative path to JPEG
    timestamp       TEXT,              -- ISO-8601 with seconds
    track_id        INTEGER,           -- ByteTrack ID
    confidence      REAL               -- Vehicle detection confidence
);

CREATE INDEX idx_timestamp ON violations(timestamp);
CREATE INDEX idx_plate ON violations(plate_text);
```

**Configuration:**
- WAL mode (`PRAGMA journal_mode=WAL`) for concurrent read/write
- `check_same_thread=False` for multi-thread access
- Foreign keys enabled

**Public API:**
| Method | Signature | Description |
|--------|-----------|-------------|
| `insert_violation(...)` | `(...) -> str` | Insert record, return violation_id |
| `fetch_all()` | `() -> pd.DataFrame` | All violations, newest first |
| `fetch_recent(limit)` | `(int) -> pd.DataFrame` | Last N violations |
| `get_stats()` | `() -> Dict` | Aggregated dashboard stats |
| `export_csv(path)` | `(Path) -> Path` | Full CSV export |
| `delete_violation(id)` | `(str) -> bool` | Remove by violation_id |

**Violation ID Generation:**
```python
vid = f"VIO-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
# Example: VIO-20241215143022-A3B7F1
```

---

### 2.4 `config/settings.py` — Central Configuration

**All tunable parameters in single file (no code changes needed for deployment):**

| Category | Parameters |
|----------|------------|
| **Paths** | `BASE_DIR`, `DATA_DIR`, `MODELS_DIR`, `VIOLATIONS_IMG`, `DB_PATH`, `REPORTS_DIR` |
| **Models** | `VEHICLE_MODEL`, `LPR_MODEL`, `SEATBELT_MODEL` |
| **Thresholds** | `VEHICLE_CONF=0.45`, `LPR_CONF=0.50`, `SEATBELT_CONF=0.55`, `OCR_MIN_CONF=0.60` |
| **Classes** | `VEHICLE_CLASSES=[2,3,5,7]` (COCO: car, motorcycle, bus, truck) |
| **Zones** | `DETECTION_ZONE`, `VIOLATION_ZONE` (normalized 0-1 quadrilaterals) |
| **Speed** | `PIXELS_PER_METER=12.0`, `SPEED_LIMIT_KMH=60`, `FPS_ASSUMED=25` |
| **Performance** | `LPR_EVERY_N_FRAMES=3`, `SEATBELT_EVERY_N_FRAMES=5`, `INFERENCE_QUEUE_MAXSIZE=8` |
| **Night Mode** | `NIGHT_MODE_AUTO=True`, `NIGHT_BRIGHTNESS_THRESH=60`, `CLAHE_CLIP_LIMIT=3.0`, `CLAHE_TILE_GRID=(8,8)` |
| **Tracker** | `TRACKER_TRACK_THRESH=0.5`, `TRACKER_MATCH_THRESH=0.8`, `TRACKER_BUFFER_FRAMES=30` |
| **UI** | `FRAME_DISPLAY_WIDTH=720` |

---

### 2.5 `utils/image_utils.py` — Image Preprocessing

**Night Enhancement Pipeline:**
```
Input Frame
    │
    ├─▶ is_low_light() ──No──▶ Return original
    │
    Yes
    │
    ├─▶ gamma_correction(γ=1.4)  # LUT-based shadow lift
    │
    ├─▶ apply_clahe()            # LAB L-channel, clipLimit=3.0, tiles=8×8
    │
    └─▶ (optional) denoise()     # fastNlMeansDenoisingColored (commented for speed)
```

**Crop Helpers:**
| Function | Purpose |
|----------|---------|
| `safe_crop(frame, x1,y1,x2,y2, pad)` | Bounded crop with padding; returns None if invalid |
| `windshield_crop(frame, vx1,vy1,vx2,vy2)` | Heuristic: top 45% of vehicle bbox |
| `resize_for_display(frame, target_width)` | Aspect-preserving resize for Streamlit |
| `overlay_text(frame, text, pos, color, ...)` | Drop-shadow text for readability |

---

## 3. Data Flow Specification

### 3.1 Frame Processing Pipeline

```
┌────────────────────────────────────────────────────────────────────────────┐
                        FRAME PROCESSING PIPELINE (per frame)
└────────────────────────────────────────────────────────────────────────────┘

RAW FRAME (BGR, H×W×3)
    │
    ▼
[0] ENHANCEMENT (if low-light)
    │  ├─ gamma_correction(γ=1.4)
    │  └─ CLAHE on L-channel (LAB)
    │
    ▼
ENHANCED FRAME
    │
    ├─▶ Scale zones: DETECTION_ZONE, VIOLATION_ZONE (norm → px)
    │
    ▼
[1] VEHICLE DETECTION (YOLOv8)
    │  ├─ predict(enhanced, conf=0.45, classes=[2,3,5,7])
    │  └─ sv.Detections.from_ultralytics()
    │
    ▼
[2] TRACKING (ByteTrack)
    │  └─ tracker.update_with_detections(detections)
    │     → adds track_id to each detection
    │
    ▼
TRACKED DETECTIONS: List[(xyxy, conf, cls_id, track_id)]
    │
    ├─▶ Draw zones on annotated frame
    │
    ▼
FOR EACH DETECTION (parallelizable but sequential in current impl):
    │
    ├─ Centroid (cx, cy) = ((x1+x2)/2, (y1+y2)/2)
    ├─ Zone tests: in_det_zone, in_vio_zone
    ├─ Speed = speed_est.update(track_id, cx, cy)
    ├─ Cache init: {plate:"—", seatbelt:"Unknown", speed:0, challan_issued:False}
    │
    ├─ IF in_det_zone AND frame_count % 3 == 0:
    │    ├─ vehicle_crop = safe_crop(enhanced, x1,y1,x2,y2)
    │    ├─ plate, conf = LPRProcessor.run(vehicle_crop)
    │    └─ cache["plate"] = plate (if valid)
    │
    ├─ IF in_det_zone AND frame_count % 5 == 0:
    │    ├─ ws_crop = windshield_crop(enhanced, x1,y1,x2,y2)
    │    ├─ status, conf = SeatbeltDetector.run(ws_crop)
    │    └─ cache["seatbelt"] = status
    │
    ├─ Violation Check:
    │    is_speeding = speed > SPEED_LIMIT_KMH (60)
    │    no_seatbelt = cache["seatbelt"] == "Not Worn"
    │    is_violation = in_vio_zone AND (is_speeding OR no_seatbelt)
    │
    ├─ IF is_violation AND NOT cache["challan_issued"]:
    │    ├─ cache["challan_issued"] = True
    │    ├─ img_path = _save_violation_image(original_frame, bbox, track_id)
    │    ├─ DB.insert_violation(vehicle_type, plate, speed, seatbelt, img_path, track_id, conf)
    │    └─ events.append({violation_id, plate, speed, seatbelt, type})
    │
    ├─ Draw bbox (red=violation, orange=det_zone, green=other)
    └─ Draw label: "ID:N | PLATE | SPEED km/h | SB:STATUS"
    │
    ▼
ANNOTATED FRAME + EVENTS LIST
    │
    ▼
Return to caller → enqueued to _result_q
```

### 3.2 Queue Data Structures

**Input Queue (`_frame_q`):**
```python
Queue[Tuple[np.ndarray, float]]  # (frame_copy, fps)
maxsize = 8
```

**Output Queue (`_result_q`):**
```python
Queue[Tuple[np.ndarray, List[Dict]]]  # (annotated_frame, events)
maxsize = 8

Event Dict:
{
    "violation_id": "VIO-20241215143022-A3B7F1",
    "plate": "ABC123",
    "speed": 72.5,
    "seatbelt": "Not Worn",
    "type": "car"
}
```

---

## 4. Calibration & Configuration Procedures

### 4.1 Speed Calibration (Pixels per Meter)

**Required:** Physical measurement on target road.

**Procedure:**
1. Place two markers on road **exactly D meters apart** (e.g., 10 m)
2. Note pixel coordinates in camera frame: `P1=(x1,y1)`, `P2=(x2,y2)`
3. Compute pixel distance: `P = sqrt((x2-x1)² + (y2-y1)²)`
4. Calculate: `PIXELS_PER_METER = P / D`
5. Update `config/settings.py`:
   ```python
   PIXELS_PER_METER = 12.0  # Replace with computed value
   ```

**Validation:** Drive at known speed (e.g., 60 km/h), verify estimated speed ±10%.

---

### 4.2 Zone Configuration

**Zones defined as normalized coordinates (0.0–1.0, 0.0–1.0):**
```python
# Order: [Top-Left, Top-Right, Bottom-Right, Bottom-Left]
DETECTION_ZONE = [(0.1, 0.3), (0.9, 0.3), (0.95, 0.85), (0.05, 0.85)]
VIOLATION_ZONE = [(0.2, 0.45), (0.8, 0.45), (0.85, 0.80), (0.15, 0.80)]
```

**Adjustment Guidelines:**
- **Detection Zone:** Wider area where LPR/Seatbelt should run (saves compute)
- **Violation Zone:** Subset where violations are legally actionable
- **Violation Zone ⊂ Detection Zone** (violation zone fully inside detection zone)
- Scale automatically adapts to any resolution

---

### 4.3 Model Deployment

**Directory Structure:**
```
models/
├── yolov8n.pt          # Auto-downloaded by Ultralytics (vehicle detection)
├── lpr_yolov8.pt       # Custom trained: License Plate Detection
└── seatbelt_yolov8.pt  # Custom trained: Seatbelt Classification
```

**Fallback Behavior:** If custom models missing, system falls back to `yolov8n.pt` for all three tasks (allows pipeline verification without custom weights).

**Training Data Sources:**
| Model | Recommended Datasets | Training Command |
|-------|---------------------|------------------|
| LPR | UFPR-ALPR, OpenALPR, Roboflow LP | `yolo train model=yolov8n.pt data=lp.yaml epochs=100` |
| Seatbelt | Roboflow "seatbelt" datasets | `yolo train model=yolov8n.pt data=sb.yaml epochs=100` |

---

## 5. Deployment Specifications

### 5.1 System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **CPU** | 4 cores (x86_64/ARM64) | 8+ cores |
| **RAM** | 8 GB | 16+ GB |
| **GPU** | Optional (CPU fallback) | NVIDIA RTX 3060+ (8GB VRAM) |
| **Storage** | 10 GB free | 50+ GB SSD |
| **OS** | Linux (Ubuntu 22.04+), Windows 10+, macOS 12+ | Ubuntu 22.04 LTS |
| **Python** | 3.10 | 3.11/3.12 |
| **CUDA** | N/A | 12.1 (for GPU) |

### 5.2 Installation

```bash
# 1. Clone & setup
git clone <repo>
cd Smart-Traffic-Enforcement
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. Install CPU dependencies
pip install -r requirements.txt

# 3. Optional: GPU acceleration
pip install torch==2.3.0+cu121 torchvision==0.18.0+cu121 \
    --extra-index-url https://download.pytorch.org/whl/cu121

# 4. Add model weights to models/
#    - yolov8n.pt (auto)
#    - lpr_yolov8.pt (custom)
#    - seatbelt_yolov8.pt (custom)

# 5. Configure settings.py for your camera
#    - PIXELS_PER_METER
#    - DETECTION_ZONE / VIOLATION_ZONE
#    - SPEED_LIMIT_KMH

# 6. Run
streamlit run app.py
```

### 5.3 Multi-Camera Deployment

**Architecture:** One `app.py` process per camera, all sharing same SQLite DB.

```bash
# Terminal 1 - Camera 1
streamlit run app.py --server.port 8501

# Terminal 2 - Camera 2
streamlit run app.py --server.port 8502

# Terminal 3 - Camera 3
streamlit run app.py --server.port 8503
```

**Considerations:**
- Each process has own inference worker thread
- SQLite WAL handles concurrent writes
- Shared `violations_img/` directory for evidence
- Monitor total CPU/GPU utilization

### 5.4 RTSP Camera Integration

**Sidebar Input Format:**
```
rtsp://username:password@192.168.1.100:554/stream1
rtsp://admin:pass@10.0.0.50:554/h264/ch1/main/av_stream
```

**Requirements:**
- H.264/H.265 codec support (OpenCV FFMPEG backend)
- Network latency < 200ms for real-time feel
- Static IP or reserved DHCP for cameras

---

## 6. Performance Optimization

### 6.1 Frame Skipping Strategy

| Model | Frequency | Rationale |
|-------|-----------|-----------|
| Vehicle Detection (YOLOv8) | Every frame | Required for continuous tracking |
| LPR | Every 3rd frame | Plate text stable for 0.5–2s; saves ~66% LPR compute |
| Seatbelt | Every 5th frame | Slow-changing; high compute cost; saves ~80% seatbelt compute |

**Zone-Gated Execution:** LPR/Seatbelt only run when `point_in_polygon(centroid, detection_zone)` — saves ~70% compute on wide-area cameras.

---

### 6.2 GPU Acceleration

**Enable in `requirements.txt`:**
```txt
torch==2.3.0+cu121 --extra-index-url https://download.pytorch.org/whl/cu121
torchvision==0.18.0+cu121 --extra-index-url https://download.pytorch.org/whl/cu121
```

**Verify GPU Usage:**
```python
import torch
print(torch.cuda.is_available())  # Should be True
print(torch.cuda.get_device_name(0))
```

**YOLO Auto-Device:** Ultralytics YOLO automatically uses CUDA if available.

---

### 6.3 Night Mode Tuning

**Parameters in `settings.py`:**
```python
NIGHT_MODE_AUTO = True
NIGHT_BRIGHTNESS_THRESH = 60    # Mean pixel value (0-255) trigger
CLAHE_CLIP_LIMIT = 3.0          # Contrast limiting (2.0-4.0)
CLAHE_TILE_GRID = (8, 8)        # Local region size
```

**Deployment Tuning:**
1. Monitor `is_low_light()` trigger rate in logs
2. Adjust `NIGHT_BRIGHTNESS_THRESH` per site (50-80 typical)
3. Increase `CLAHE_CLIP_LIMIT` for very dark tunnels (up to 4.0)
4. Enable `denoise()` in `enhance_frame()` if GPU available and FPS permits

---

## 7. Testing & Validation

### 7.1 Unit Test Coverage (Recommended)

| Module | Test Cases |
|--------|------------|
| `SpeedEstimator` | Known displacement → correct km/h; dt edge cases; track reset |
| `LPRProcessor` | Mock YOLO/EasyOCR; valid plate; low confidence; empty result |
| `SeatbeltDetector` | Mock YOLO; Worn/Not Worn/Unknown; no detection |
| `DatabaseManager` | Insert/fetch roundtrip; duplicate violation_id; stats query; export |
| `image_utils` | `is_low_light` threshold; CLAHE preserves hue; crop bounds |
| `zone helpers` | `scale_zone` at various resolutions; `point_in_polygon` edge cases |

### 7.2 Integration Test Scenarios

| Scenario | Expected Result |
|----------|-----------------|
| Webcam start/stop | Engine starts, processes frames, stops cleanly |
| RTSP stream | Connects, displays, handles reconnect on dropout |
| Video file playback | Processes to end, stops, shows "stream ended" |
| Violation event | DB record + image file + event in UI |
| Duplicate prevention | Single challan per track_id per violation zone entry |
| Night mode toggle | Enhancement activates below threshold |
| Multi-camera | 2+ instances write to same DB without lock errors |

### 7.3 Accuracy Benchmarks (Target)

| Metric | Target | Validation Method |
|--------|--------|-------------------|
| Vehicle Detection mAP@0.5 | ≥ 0.90 | COCO val subset + custom road footage |
| LPR Character Accuracy | ≥ 85% | UFPR-ALPR test set + local plates |
| Seatbelt Classification | ≥ 80% | Roboflow test set + manual audit |
| Speed Estimation Error | ≤ 10% | Controlled drives at known speeds |
| False Violation Rate | < 5% | 1000-frame manual review |

---

## 8. Logging & Monitoring

### 8.1 Log Structure (loguru)

**Format:** JSON structured logs with rotation
```python
logger.add("logs/traffic_{time}.log", rotation="100 MB", retention="30 days", serialize=True)
```

**Key Log Events:**
| Level | Event | Fields |
|-------|-------|--------|
| INFO | Engine start/stop | `camera_source`, `fps` |
| INFO | Model loaded | `model_name`, `load_time_ms` |
| SUCCESS | Violation saved | `violation_id`, `plate`, `speed`, `track_id` |
| WARNING | LPR/Seatbelt error | `error`, `track_id`, `frame_count` |
| ERROR | Inference loop crash | `traceback`, `frame_count` |
| DEBUG | Queue depth | `frame_q_size`, `result_q_size` |

### 8.2 Health Checks

**Dashboard Indicators:**
- Live badge (red pulse) = actively receiving frames
- Frame counter = processed frame count
- FPS display = actual processing rate
- Queue depths (debug mode)

**External Monitoring:**
```bash
# Process health
pgrep -f "streamlit run app.py"

# DB integrity
sqlite3 data/db/traffic.db "PRAGMA integrity_check;"

# Disk space
df -h data/violations_img/
```

---

## 9. Security Considerations

### 9.1 Data Protection
- **SQLite WAL mode** — atomic writes, crash resilience
- **Image files** — written once, never modified (append-only evidence)
- **Violation IDs** — UUID component prevents enumeration
- **No PII in logs** — plate text only in violation records, not logs

### 9.2 Network Security
- Streamlit binds to `localhost` by default (not 0.0.0.0)
- For remote access: use SSH tunnel or VPN
- RTSP credentials in URL — consider env vars for production

### 9.3 Privacy Compliance
- **Face Blurring** — Not yet implemented; roadmap item
- **Data Retention** — Configure via cron job: `DELETE FROM violations WHERE timestamp < date('now', '-7 years')`
- **Access Control** — Deploy behind authentication proxy (nginx + auth_basic / OAuth)

---

## 10. Troubleshooting Guide

### 10.1 Common Issues

| Symptom | Cause | Resolution |
|---------|-------|------------|
| "Stream ended" immediately | Wrong RTSP URL / codec | Test with `ffplay rtsp://...`; ensure H.264 |
| Low FPS (<10) | CPU inference bottleneck | Enable GPU; reduce `FRAME_DISPLAY_WIDTH`; increase frame skip |
| No violations detected | Zone miscalibration | Visualize zones; adjust normalized coords in settings.py |
| LPR returns "UNKNOWN" | Plate model missing / OCR confidence | Verify `lpr_yolov8.pt` exists; check `OCR_MIN_CONF` |
| Seatbelt always "Unknown" | Model missing / windshield crop wrong | Verify `seatbelt_yolov8.pt`; check crop heuristic |
| Speed always 0 | `PIXELS_PER_METER` not calibrated | Follow calibration procedure in §4.1 |
| Database locked | Multiple processes, no WAL | Verify `PRAGMA journal_mode=WAL` in `_connect()` |
| CUDA OOM | Batch size / model too large | Use `yolov8n.pt` (nano); reduce queue size |

### 10.2 Debug Mode

Enable verbose logging:
```python
# In app.py or inference_engine.py
logger.remove()
logger.add(sys.stderr, level="DEBUG")
```

Key debug outputs:
- Frame queue sizes (should stay < maxsize)
- Per-frame processing time
- Zone membership per track
- LPR/Seatbelt trigger frames

---

## 11. API Reference (Internal)

### 11.1 InferenceEngine

```python
engine = InferenceEngine(db)
engine.start()
engine.push_frame(frame, fps)  # Non-blocking, returns bool
result = engine.get_result(timeout=0.05)  # Returns (annotated, events) or None
engine.stop()
```

### 11.2 DatabaseManager

```python
db = DatabaseManager(DB_PATH)
vid = db.insert_violation(vehicle_type, plate, speed, seatbelt, img_path, track_id, conf)
df = db.fetch_all()
df = db.fetch_recent(100)
stats = db.get_stats()
db.export_csv(Path("export.csv"))
```

### 11.3 Settings Access

```python
from config.settings import (
    SPEED_LIMIT_KMH, PIXELS_PER_METER,
    DETECTION_ZONE, VIOLATION_ZONE,
    LPR_EVERY_N_FRAMES, SEATBELT_EVERY_N_FRAMES,
    NIGHT_BRIGHTNESS_THRESH, CLAHE_CLIP_LIMIT,
    # ... all config values
)
```

---

## 12. Future Technical Roadmap

| Phase | Technical Improvements |
|-------|------------------------|
| **v1.1** | Face blurring (MediaPipe), audit logging, config hot-reload |
| **v1.2** | REST API (FastAPI) for external integration, PostgreSQL support |
| **v1.3** | Multi-GPU inference (model parallel), ONNX export for TensorRT |
| **v2.0** | Distributed architecture: Camera Edge Nodes → Central Collector → Analytics |
| **v2.1** | ANPR watchlist integration (stolen vehicles, warrants), real-time alerts |
| **v2.2** | Violation heatmaps, predictive deployment, court evidence package automation |

---

## 13. Appendix: File Inventory

```
Smart-Traffic-Enforcement/
├── app.py                           # Streamlit dashboard (entry point)
├── requirements.txt                 # Python dependencies
├── packages.txt                     # System packages (for Docker/Cloud)
├── README.md                        # Project documentation
├── PRODUCT_REQUIREMENTS_DOCUMENT.md # This document (PRD)
├── TECHNICAL_REQUIREMENTS_DOCUMENT.md # This document (TRD)
├── config/
│   ├── __init__.py
│   └── settings.py                  # All configuration parameters
├── src/
│   ├── __init__.py
│   ├── inference_engine.py          # Core AI pipeline (threaded)
│   └── database_manager.py          # SQLite persistence layer
├── utils/
│   ├── __init__.py
│   └── image_utils.py               # Preprocessing & crop helpers
├── models/                          # Model weights (.pt files)
│   ├── yolov8n.pt
│   ├── lpr_yolov8.pt
│   └── seatbelt_yolov8.pt
├── data/
│   ├── db/
│   │   └── traffic.db               # SQLite database (auto-created)
│   └── violations_img/              # Evidence images (auto-created)
└── reports/                         # Export output (auto-created)
```

---

*End of Technical Requirements Document*