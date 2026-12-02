# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Smart Traffic Enforcement System** — Production-grade AI pipeline for real-time traffic violation detection (speeding, license plate recognition, seatbelt compliance). Built with YOLOv8, ByteTrack (via Ultralytics), EasyOCR, and Streamlit.

## Quick Commands

```bash
# Run from project root: /media/meesam/E4FAB865FAB83620/smarttrafficproject/Smart-Traffic-Enforcement
./run.sh                          # One-command startup (creates venv, installs deps, validates, runs)
cd smart_traffic_enforcement
source venv/bin/activate
streamlit run app.py --server.port 8501   # Manual dev run

# Docker
docker build -t smart-traffic-enforcement .
docker run -d -p 8501:8501 -v $(pwd)/data:/app/data smart-traffic-enforcement

# Multi-camera
docker-compose up -d

# Calibration helpers
python -m config.settings --validate
python -m config.settings --calibrate X1 Y1 X2 Y2 DIST_M
python -m config.settings --preview frame.jpg -o output.jpg

# Model training
cd smart_traffic_enforcement/training
python train_models.py --task lpr --epochs 100
python train_models.py --task seatbelt --epochs 100

# Verification
cd smart_traffic_enforcement
python verify_pipeline.py
```

## Architecture

```
smart_traffic_enforcement/
├── app.py                      # Streamlit dashboard (entry point)
├── src/
│   ├── inference_engine.py     # 3-model pipeline + multi-threading
│   └── database_manager.py     # SQLite CRUD + export (WAL mode)
├── utils/
│   └── image_utils.py          # Night-mode CLAHE, crop helpers, drawing
├── config/
│   └── settings.py             # All tunable parameters (single source of truth)
├── models/                     # .pt weights (yolov8n.pt auto-downloaded)
├── data/
│   ├── db/traffic.db           # SQLite (auto-created, WAL mode)
│   └── violations_img/         # Evidence snapshots
├── reports/                    # CSV/PDF exports
└── verify_pipeline.py          # 9 smoke tests
```

### Pipeline Flow

```
Main Thread (UI)                    Worker Thread (AI)
┌──────────────┐                    ┌─────────────────────────────┐
│  cv2.read()  │──push_frame()──▶  │  frame_queue (maxsize=8)    │
│  get_result()│◀─get_result()─────│                             │
└──────────────┘                    │ ① YOLOv8 Vehicle + track()  │
                                    │ ② Zone check (polygon)      │
                                    │ ③ SpeedEstimator (px→km/h)  │
                                    │ ④ LPR (every 3rd frame)     │
                                    │ ⑤ Seatbelt (every 5th frame)│
                                    │ ⑥ Violation → SQLite + JPG  │
                                    └─────────────────────────────┘
```

## Key Design Patterns

1. **Zone-gated inference**: LPR/Seatbelt only run when centroid enters `DETECTION_ZONE` (saves ~70% compute)
2. **Frame skipping**: Vehicle every frame, LPR every 3, Seatbelt every 5
3. **Thread safety**: Bounded queues (`maxsize=8`), `threading.Lock` for DB, WAL mode SQLite
4. **Graceful fallback**: Missing custom models → `yolov8n.pt` (allows pipeline testing)
5. **Evidence integrity**: VIO-YYYYMMDDHHMMSS-XXXXXX IDs, JPEG 92% quality, immutable after write

## Critical Configuration (config/settings.py)

All deployment parameters in one file — no code changes needed:
- `PIXELS_PER_METER` — **Must calibrate per camera** (physical markers)
- `DETECTION_ZONE`, `VIOLATION_ZONE` — Normalized [0-1] quadrilaterals, `VIOLATION_ZONE ⊂ DETECTION_ZONE`
- `SPEED_LIMIT_KMH`, `LPR_EVERY_N_FRAMES`, `SEATBELT_EVERY_N_FRAMES`
- Night mode: `NIGHT_BRIGHTNESS_THRESH=60`, `CLAHE_CLIP_LIMIT=3.0`

## Verification

Run `python verify_pipeline.py` — 9 tests:
1. Config validation
2. SpeedEstimator logic (monotonic clock)
3. Zone helpers (scaling, point-in-polygon)
4. DatabaseManager (insert/fetch/stats/export/integrity)
5. Image utilities (enhance, crop, windshield)
6. Queue logic (bounded, non-blocking)
7. Dry-run inference (synthetic frames)
8. CSV/PDF export
9. App imports

## Common Tasks

| Task | Location |
|------|----------|
| Add new violation type | `inference_engine.py:_process_frame()` + DB schema |
| Change tracking algorithm | `inference_engine.py:_load_vehicle_model()` (tracker=) |
| Tune night mode | `config/settings.py` + `utils/image_utils.py` |
| Add DB column | `database_manager.py:_init_schema()` + `insert_violation()` |
| New dashboard tab | `app.py` (st.tabs) |

## Deployment Notes

- **GPU**: Uncomment CUDA lines in requirements.txt
- **RTSP**: Enter `rtsp://user:pass@ip:port/stream` in sidebar
- **Multi-camera**: One `app.py` process per camera on different ports, shared SQLite DB
- **Systemd**: `smart_traffic_enforcement.service` for auto-start on Linux

## Files Requiring Per-Deployment Calibration

1. `models/lpr_yolov8.pt` — Train on local plate format
2. `models/seatbelt_yolov8.pt` — Train on local seatbelt data
3. `config/settings.py` — `PIXELS_PER_METER`, zones, speed limit