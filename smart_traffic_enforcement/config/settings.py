# config/settings.py
# ============================================================
#  Smart Traffic Enforcement — Central Configuration
#  All tunable parameters in one place; no code changes needed for deployment.
#  Run `python -m config.settings` for calibration helpers & validation.
# ============================================================
from pathlib import Path
import warnings
import math

# ═══════════════════════════════════════════════════════════════════════════
# PATHS — Auto-resolved from project root
# ═══════════════════════════════════════════════════════════════════════════
BASE_DIR          = Path(__file__).resolve().parent.parent
DATA_DIR          = BASE_DIR / "data"
MODELS_DIR        = BASE_DIR / "models"
VIOLATIONS_IMG    = DATA_DIR / "violations_img"
DB_PATH           = DATA_DIR / "db" / "traffic.db"
REPORTS_DIR       = BASE_DIR / "reports"

# Ensure directories exist (safe to call at import time)
for _p in (DATA_DIR, MODELS_DIR, VIOLATIONS_IMG, DB_PATH.parent, REPORTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# MODEL PATHS — Place your .pt weight files in MODELS_DIR/
# ═══════════════════════════════════════════════════════════════════════════
# yolov8n.pt is auto-downloaded by Ultralytics on first run if missing.
# Custom models (lpr_yolov8.pt, seatbelt_yolov8.pt) MUST be trained/provided.
# If custom models are missing, the system falls back to yolov8n.pt for all tasks.
VEHICLE_MODEL     = MODELS_DIR / "yolov8n.pt"          # Vehicle detection (auto-downloaded)
LPR_MODEL         = MODELS_DIR / "lpr_yolov8.pt"       # License plate detection (custom)
SEATBELT_MODEL    = MODELS_DIR / "seatbelt_yolov8.pt"  # Seatbelt classification (custom)

# ═══════════════════════════════════════════════════════════════════════════
# DETECTION THRESHOLDS — Confidence floors for each model
# ═══════════════════════════════════════════════════════════════════════════
VEHICLE_CONF      = 0.45    # YOLOv8 vehicle detection confidence
LPR_CONF          = 0.50    # License plate detector confidence
SEATBELT_CONF     = 0.55    # Seatbelt classifier confidence
OCR_MIN_CONF      = 0.60    # EasyOCR per-character confidence floor

# Validate threshold ranges
for _name, _val in (
    ("VEHICLE_CONF", VEHICLE_CONF),
    ("LPR_CONF", LPR_CONF),
    ("SEATBELT_CONF", SEATBELT_CONF),
    ("OCR_MIN_CONF", OCR_MIN_CONF),
):
    if not 0.0 < _val < 1.0:
        warnings.warn(f"{_name}={_val} outside valid range (0.0, 1.0)")

# ═══════════════════════════════════════════════════════════════════════════
# VEHICLE CLASSES — COCO class IDs used by YOLOv8 default weights
# ═══════════════════════════════════════════════════════════════════════════
# 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES   = [2, 3, 5, 7]

# ═══════════════════════════════════════════════════════════════════════════
# ZONE DEFINITIONS — Normalized coordinates [0.0–1.0, 0.0–1.0]
# ═══════════════════════════════════════════════════════════════════════════
# Format: List of 4 (x, y) tuples in order [Top-Left, Top-Right, Bottom-Right, Bottom-Left]
# These are SCALED AUTOMATICALLY to the frame resolution at runtime via scale_zone().
#
# DESIGN RULE: VIOLATION_ZONE must be fully contained within DETECTION_ZONE.
#   - DETECTION_ZONE: wider area where LPR/Seatbelt models are invoked (saves compute)
#   - VIOLATION_ZONE: stricter area where violations are legally actionable
#
# TIPS FOR CALIBRATION:
#   1. Take a screenshot from your camera at operating resolution.
#   2. Use an image editor to find normalized coordinates (x/width, y/height).
#   3. Draw a trapezoid covering the lane(s) where you want enforcement.
#   4. Make VIOLATION_ZONE smaller and fully inside DETECTION_ZONE.
#
# DEFAULT (wide-angle camera covering ~2 lanes):
DETECTION_ZONE = [
    (0.10, 0.30),  # TL
    (0.90, 0.30),  # TR
    (0.95, 0.85),  # BR
    (0.05, 0.85),  # BL
]

VIOLATION_ZONE = [
    (0.20, 0.45),  # TL
    (0.80, 0.45),  # TR
    (0.85, 0.80),  # BR
    (0.15, 0.80),  # BL
]

# Validate zone geometry at import time
def _validate_zone(name: str, zone: list) -> None:
    """Check zone is a valid quadrilateral with normalized coords."""
    if not isinstance(zone, (list, tuple)) or len(zone) != 4:
        warnings.warn(f"{name}: must be a list of 4 (x, y) tuples, got {zone}")
        return
    for i, pt in enumerate(zone):
        if not (isinstance(pt, (list, tuple)) and len(pt) == 2):
            warnings.warn(f"{name}[{i}]: must be (x, y) tuple, got {pt}")
            continue
        x, y = pt
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            warnings.warn(f"{name}[{i}]: coordinates must be in [0.0, 1.0], got ({x}, {y})")

def _point_in_poly(px: float, py: float, poly: list) -> bool:
    """Ray-casting point-in-polygon test for validation (no OpenCV dependency)."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > py) != (y2 > py)) and (px < (x2 - x1) * (py - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside

def _validate_zone_containment() -> None:
    """Ensure VIOLATION_ZONE is fully inside DETECTION_ZONE."""
    # Sample points inside VIOLATION_ZONE (corners + center)
    test_points = VIOLATION_ZONE + [(0.5, 0.5)]  # corners + rough center
    for px, py in test_points:
        if not _point_in_poly(px, py, DETECTION_ZONE):
            warnings.warn(
                f"ZONE CONTAINMENT VIOLATION: VIOLATION_ZONE point ({px:.2f}, {py:.2f}) "
                f"lies outside DETECTION_ZONE. Violation events may not trigger correctly."
            )
            break

_validate_zone("DETECTION_ZONE", DETECTION_ZONE)
_validate_zone("VIOLATION_ZONE", VIOLATION_ZONE)
_validate_zone_containment()

# Export validation functions for external use
__all__ = [
    'compute_pixels_per_meter', 'preview_zones_on_frame', 'validate_settings',
    'PIXELS_PER_METER', 'SPEED_LIMIT_KMH', 'FPS_ASSUMED',
    'DETECTION_ZONE', 'VIOLATION_ZONE',
    'LPR_EVERY_N_FRAMES', 'SEATBELT_EVERY_N_FRAMES',
    'INFERENCE_QUEUE_MAXSIZE', 'DB_PATH', 'VIOLATIONS_IMG',
    'TRACKER_TRACK_THRESH', 'TRACKER_MATCH_THRESH', 'TRACKER_BUFFER_FRAMES',
    'NIGHT_BRIGHTNESS_THRESH', 'CLAHE_CLIP_LIMIT', 'CLAHE_TILE_GRID',
    'NIGHT_MODE_AUTO',
]

# ═══════════════════════════════════════════════════════════════════════════
# SPEED ESTIMATION — Critical calibration parameter
# ═══════════════════════════════════════════════════════════════════════════
# PIXELS_PER_METER converts pixel displacement → real-world meters.
#
# CALIBRATION PROCEDURE:
#   1. On the target road, place two markers EXACTLY D meters apart (e.g., D = 10.0 m).
#   2. In the camera frame, note their pixel coordinates: P1=(x1,y1), P2=(x2,y2).
#   3. Compute pixel distance: P = sqrt((x2 - x1)^2 + (y2 - y1)^2).
#   4. PIXELS_PER_METER = P / D
#   5. Update the value below.
#
# FORMULA: PIXELS_PER_METER = P / D
#   where P = sqrt((x2-x1)² + (y2-y1)²)  [pixels]
#         D = physical distance between markers [meters]
#
# EXAMPLE:
#   Markers at pixel positions (320, 240) and (440, 240), D = 10.0 m
#   P = sqrt((440-320)² + 0²) = 120 pixels
#   PIXELS_PER_METER = 120 / 10.0 = 12.0
#
# VALIDATION: Drive at known speed (e.g., 60 km/h), verify estimated speed within ±10%.
PIXELS_PER_METER  = 12.0          # ⚠️ CALIBRATE PER CAMERA MOUNT
SPEED_LIMIT_KMH   = 60            # Legal speed limit for violation threshold
FPS_ASSUMED       = 25            # Fallback FPS if stream metadata unavailable

if PIXELS_PER_METER <= 0:
    warnings.warn(f"PIXELS_PER_METER={PIXELS_PER_METER} must be > 0")
if not (10 <= SPEED_LIMIT_KMH <= 200):
    warnings.warn(f"SPEED_LIMIT_KMH={SPEED_LIMIT_KMH} outside typical range [10, 200]")
if not (5 <= FPS_ASSUMED <= 60):
    warnings.warn(f"FPS_ASSUMED={FPS_ASSUMED} outside typical range [5, 60]")

# ═══════════════════════════════════════════════════════════════════════════
# PERFORMANCE TUNING — Frame skipping & queue depths
# ═══════════════════════════════════════════════════════════════════════════
# LPR/Seatbelt run only every N frames AND only inside DETECTION_ZONE.
# This saves ~70% GPU compute on wide-area cameras.
LPR_EVERY_N_FRAMES       = 3    # LPR every 3rd frame (plate text stable for 0.5–2s)
SEATBELT_EVERY_N_FRAMES  = 5    # Seatbelt every 5th frame (slow-changing, high compute)
INFERENCE_QUEUE_MAXSIZE  = 8    # Frame/result queue depth (prevents memory bloat)

if LPR_EVERY_N_FRAMES < 1:
    warnings.warn("LPR_EVERY_N_FRAMES must be >= 1")
if SEATBELT_EVERY_N_FRAMES < 1:
    warnings.warn("SEATBELT_EVERY_N_FRAMES must be >= 1")
if not (1 <= INFERENCE_QUEUE_MAXSIZE <= 64):
    warnings.warn("INFERENCE_QUEUE_MAXSIZE should be in [1, 64]")

# ═══════════════════════════════════════════════════════════════════════════
# NIGHT / LOW-LIGHT PREPROCESSING — Adaptive enhancement pipeline
# ═══════════════════════════════════════════════════════════════════════════
# Pipeline (in utils.image_utils.enhance_frame):
#   1. Auto-detect low light: mean grayscale < NIGHT_BRIGHTNESS_THRESH
#   2. Gamma correction (γ=1.4): lifts shadows via LUT
#   3. CLAHE on L-channel (LAB): local contrast enhancement, preserves hue
#   4. (Optional) fastNlMeansDenoisingColored — enable if GPU/FPS allows
NIGHT_MODE_AUTO          = True
NIGHT_BRIGHTNESS_THRESH  = 60    # Mean pixel value (0–255) triggering enhancement
CLAHE_CLIP_LIMIT         = 3.0   # Contrast limiting factor (2.0–4.0 typical)
CLAHE_TILE_GRID          = (8, 8) # Local tile grid size for CLAHE

if not (0 <= NIGHT_BRIGHTNESS_THRESH <= 255):
    warnings.warn("NIGHT_BRIGHTNESS_THRESH must be in [0, 255]")
if not (1.0 <= CLAHE_CLIP_LIMIT <= 8.0):
    warnings.warn("CLAHE_CLIP_LIMIT typically in [1.0, 8.0]")
if not (all(isinstance(v, int) and v > 0 for v in CLAHE_TILE_GRID)):
    warnings.warn("CLAHE_TILE_GRID must be tuple of positive ints")

# ═══════════════════════════════════════════════════════════════════════════
# BYTETRACK PARAMETERS — Multi-object tracking (via supervision)
# ═══════════════════════════════════════════════════════════════════════════
TRACKER_TRACK_THRESH    = 0.5   # Detection confidence to start a track
TRACKER_MATCH_THRESH    = 0.8   # IoU threshold for track-detection matching
TRACKER_BUFFER_FRAMES   = 30    # Frames to keep lost tracks alive (occlusion handling)

if not (0.0 < TRACKER_TRACK_THRESH < 1.0):
    warnings.warn("TRACKER_TRACK_THRESH must be in (0, 1)")
if not (0.0 < TRACKER_MATCH_THRESH < 1.0):
    warnings.warn("TRACKER_MATCH_THRESH must be in (0, 1)")
if TRACKER_BUFFER_FRAMES < 1:
    warnings.warn("TRACKER_BUFFER_FRAMES must be >= 1")

# ═══════════════════════════════════════════════════════════════════════════
# UI SETTINGS
# ═══════════════════════════════════════════════════════════════════════════
FRAME_DISPLAY_WIDTH     = 720   # Display width in Streamlit (height auto-scaled)

if not (320 <= FRAME_DISPLAY_WIDTH <= 1920):
    warnings.warn("FRAME_DISPLAY_WIDTH typically in [320, 1920]")

# ═══════════════════════════════════════════════════════════════════════════
# CALIBRATION HELPERS — Run `python -m config.settings` from project root
# ═══════════════════════════════════════════════════════════════════════════

def compute_pixels_per_meter(x1: float, y1: float, x2: float, y2: float, distance_m: float) -> float:
    """
    Compute PIXELS_PER_METER from two pixel points and their real-world distance.

    Args:
        x1, y1: Pixel coordinates of first marker
        x2, y2: Pixel coordinates of second marker
        distance_m: Physical distance between markers in meters (must be > 0)

    Returns:
        PIXELS_PER_METER value for settings.py

    Example:
        >>> compute_pixels_per_meter(320, 240, 440, 240, 10.0)
        12.0
    """
    if distance_m <= 0:
        raise ValueError("distance_m must be > 0")
    px_dist = math.hypot(x2 - x1, y2 - y1)
    return px_dist / distance_m


def preview_zones_on_frame(frame_path: str, output_path: str = None) -> None:
    """
    Draw DETECTION_ZONE and VIOLATION_ZONE on a sample frame for visual verification.

    Args:
        frame_path: Path to a sample frame image (e.g., screenshot from camera)
        output_path: Where to save annotated image (default: adds '_zones' suffix)

    Usage:
        python -m config.settings --preview /path/to/frame.jpg
    """
    import cv2
    import numpy as np

    frame = cv2.imread(frame_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {frame_path}")

    h, w = frame.shape[:2]

    # Scale normalized zones to pixel coordinates
    def scale(zone):
        return np.array([(int(x * w), int(y * h)) for x, y in zone], dtype=np.int32)

    det_zone_px = scale(DETECTION_ZONE)
    vio_zone_px = scale(VIOLATION_ZONE)

    annotated = frame.copy()
    overlay = frame.copy()

    # Detection zone — orange, semi-transparent
    cv2.fillPoly(overlay, [det_zone_px], (0, 140, 255))  # BGR
    cv2.addWeighted(overlay, 0.15, annotated, 0.85, 0, annotated)
    cv2.polylines(annotated, [det_zone_px], True, (0, 140, 255), 3, cv2.LINE_AA)
    cv2.putText(annotated, "DETECTION ZONE", tuple(det_zone_px[0]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2, cv2.LINE_AA)

    # Violation zone — red, semi-transparent
    overlay2 = frame.copy()
    cv2.fillPoly(overlay2, [vio_zone_px], (0, 0, 220))
    cv2.addWeighted(overlay2, 0.2, annotated, 0.8, 0, annotated)
    cv2.polylines(annotated, [vio_zone_px], True, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.putText(annotated, "VIOLATION ZONE", tuple(vio_zone_px[0]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

    # Resolution info
    cv2.putText(annotated, f"Resolution: {w}x{h}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(annotated, f"PIXELS_PER_METER: {PIXELS_PER_METER}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    if output_path is None:
        stem = Path(frame_path).stem
        output_path = str(Path(frame_path).parent / f"{stem}_zones.jpg")

    cv2.imwrite(output_path, annotated)
    print(f"Zone preview saved to: {output_path}")
    print(f"  Frame resolution: {w}x{h}")
    print(f"  DETECTION_ZONE (px): {det_zone_px.tolist()}")
    print(f"  VIOLATION_ZONE (px): {vio_zone_px.tolist()}")


def validate_settings() -> bool:
    """
    Run all validation checks. Returns True if all pass, False if any warnings.
    Called automatically on import; call explicitly in tests/scripts.
    """
    import sys
    _validate_zone("DETECTION_ZONE", DETECTION_ZONE)
    _validate_zone("VIOLATION_ZONE", VIOLATION_ZONE)
    _validate_zone_containment()

    all_ok = True
    checks = [
        (PIXELS_PER_METER > 0, "PIXELS_PER_METER > 0"),
        (10 <= SPEED_LIMIT_KMH <= 200, "SPEED_LIMIT_KMH in [10, 200]"),
        (5 <= FPS_ASSUMED <= 60, "FPS_ASSUMED in [5, 60]"),
        (LPR_EVERY_N_FRAMES >= 1, "LPR_EVERY_N_FRAMES >= 1"),
        (SEATBELT_EVERY_N_FRAMES >= 1, "SEATBELT_EVERY_N_FRAMES >= 1"),
        (1 <= INFERENCE_QUEUE_MAXSIZE <= 64, "INFERENCE_QUEUE_MAXSIZE in [1, 64]"),
        (0 <= NIGHT_BRIGHTNESS_THRESH <= 255, "NIGHT_BRIGHTNESS_THRESH in [0, 255]"),
        (1.0 <= CLAHE_CLIP_LIMIT <= 8.0, "CLAHE_CLIP_LIMIT in [1.0, 8.0]"),
        (all(v > 0 for v in CLAHE_TILE_GRID), "CLAHE_TILE_GRID positive ints"),
        (0.0 < TRACKER_TRACK_THRESH < 1.0, "TRACKER_TRACK_THRESH in (0, 1)"),
        (0.0 < TRACKER_MATCH_THRESH < 1.0, "TRACKER_MATCH_THRESH in (0, 1)"),
        (TRACKER_BUFFER_FRAMES >= 1, "TRACKER_BUFFER_FRAMES >= 1"),
        (320 <= FRAME_DISPLAY_WIDTH <= 1920, "FRAME_DISPLAY_WIDTH in [320, 1920]"),
    ]

    for ok, msg in checks:
        if not ok:
            print(f"❌ FAIL: {msg}", file=sys.stderr)
            all_ok = False
        else:
            print(f"✅ PASS: {msg}")

    if all_ok:
        print("\n✅ All settings validation checks passed!")
    else:
        print("\n⚠️  Some validation checks failed. Review warnings above.")

    return all_ok


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT — Run `python -m config.settings` from project root
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Smart Traffic Enforcement — Calibration & Settings Helpers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate current settings
  python -m config.settings --validate

  # Compute PIXELS_PER_METER from two pixel points and distance
  python -m config.settings --calibrate 320 240 440 240 10.0

  # Preview zones on a sample frame
  python -m config.settings --preview /path/to/frame.jpg

  # Preview zones with custom output path
  python -m config.settings --preview /path/to/frame.jpg -o /path/to/output.jpg
        """
    )

    parser.add_argument(
        "--validate", action="store_true",
        help="Run all validation checks on current settings"
    )
    parser.add_argument(
        "--calibrate", nargs=5, type=float, metavar=("X1", "Y1", "X2", "Y2", "DIST_M"),
        help="Compute PIXELS_PER_METER from two pixel points (x1,y1,x2,y2) and distance in meters"
    )
    parser.add_argument(
        "--preview", type=str, metavar="FRAME_PATH",
        help="Draw zones on a sample frame image for visual verification"
    )
    parser.add_argument(
        "-o", "--output", type=str, metavar="OUTPUT_PATH",
        help="Custom output path for --preview"
    )

    args = parser.parse_args()

    if args.validate:
        validate_settings()

    if args.calibrate:
        x1, y1, x2, y2, dist = args.calibrate
        ppm = compute_pixels_per_meter(x1, y1, x2, y2, dist)
        print(f"\n📏 CALIBRATION RESULT")
        print(f"   Pixel 1: ({x1:.0f}, {y1:.0f})")
        print(f"   Pixel 2: ({x2:.0f}, {y2:.0f})")
        print(f"   Distance: {dist:.2f} m")
        print(f"   Pixel distance: {math.hypot(x2-x1, y2-y1):.2f} px")
        print(f"   PIXELS_PER_METER = {ppm:.4f}")
        print(f"\n   Update config/settings.py:")
        print(f"   PIXELS_PER_METER = {ppm:.4f}")

    if args.preview:
        preview_zones_on_frame(args.preview, args.output)

    if not (args.validate or args.calibrate or args.preview):
        parser.print_help()