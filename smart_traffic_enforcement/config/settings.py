# config/settings.py
# ============================================================
#  Central configuration — tweak without touching core logic
# ============================================================
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────
BASE_DIR          = Path(__file__).resolve().parent.parent
DATA_DIR          = BASE_DIR / "data"
MODELS_DIR        = BASE_DIR / "models"
VIOLATIONS_IMG    = DATA_DIR / "violations_img"
DB_PATH           = DATA_DIR / "db" / "traffic.db"
REPORTS_DIR       = BASE_DIR / "reports"

# ── Model paths (place weights here after download) ──────────
VEHICLE_MODEL     = MODELS_DIR / "yolov8n.pt"          # auto-downloaded
LPR_MODEL         = MODELS_DIR / "lpr_yolov8.pt"       # custom LP detector
SEATBELT_MODEL    = MODELS_DIR / "seatbelt_yolov8.pt"  # custom SB detector

# ── Detection thresholds ─────────────────────────────────────
VEHICLE_CONF      = 0.45
LPR_CONF          = 0.50
SEATBELT_CONF     = 0.55
OCR_MIN_CONF      = 0.60        # EasyOCR character confidence floor

# ── Vehicle COCO class IDs (YOLOv8 default) ──────────────────
VEHICLE_CLASSES   = [2, 3, 5, 7]   # car, motorcycle, bus, truck

# ── Zone definitions (normalized 0-1, scaled at runtime) ─────
# Quadrilateral polygon [TL, TR, BR, BL]
DETECTION_ZONE    = [(0.1, 0.3), (0.9, 0.3), (0.95, 0.85), (0.05, 0.85)]
VIOLATION_ZONE    = [(0.2, 0.45), (0.8, 0.45), (0.85, 0.80), (0.15, 0.80)]

# ── Speed estimation ─────────────────────────────────────────
PIXELS_PER_METER  = 12.0          # calibrate per camera mount
SPEED_LIMIT_KMH   = 60
FPS_ASSUMED       = 25            # fallback if stream FPS unknown

# ── Performance tuning ───────────────────────────────────────
LPR_EVERY_N_FRAMES     = 3        # run LPR every Nth frame
SEATBELT_EVERY_N_FRAMES = 5
INFERENCE_QUEUE_MAXSIZE = 8       # thread-safe queue depth

# ── Night / low-light preprocessing ─────────────────────────
NIGHT_MODE_AUTO        = True     # auto-detect low-light frames
NIGHT_BRIGHTNESS_THRESH= 60       # mean pixel value → triggers CLAHE
CLAHE_CLIP_LIMIT       = 3.0
CLAHE_TILE_GRID        = (8, 8)

# ── Tracker (ByteTrack via supervision) ──────────────────────
TRACKER_TRACK_THRESH   = 0.5
TRACKER_MATCH_THRESH   = 0.8
TRACKER_BUFFER_FRAMES  = 30

# ── UI ────────────────────────────────────────────────────────
FRAME_DISPLAY_WIDTH    = 720      # pixels shown in Streamlit
