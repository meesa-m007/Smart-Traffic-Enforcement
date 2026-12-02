# utils/image_utils.py
# ============================================================
#  Image Preprocessing Utilities
#  Handles low-light / night-mode enhancement + crop helpers
# ============================================================
import cv2
import numpy as np
from typing import Tuple, Optional

from config.settings import (
    NIGHT_BRIGHTNESS_THRESH,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    NIGHT_MODE_AUTO,
)


# ── Night-mode / Low-light enhancement ───────────────────────

def is_low_light(frame: np.ndarray) -> bool:
    """Detect if a frame is under-exposed (grayscale mean < threshold)."""
    if frame is None or frame.size == 0:
        return False
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(gray.mean()) < NIGHT_BRIGHTNESS_THRESH
    except cv2.error:
        return False


def apply_clahe(frame: np.ndarray) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Operates on the L-channel of LAB color space so hue is preserved.

    Best for: night footage, tunnels, parking garages, dawn/dusk.
    """
    if frame is None or frame.size == 0:
        return frame
    try:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID
        )
        l_eq = clahe.apply(l)

        lab_eq = cv2.merge([l_eq, a, b])
        return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    except cv2.error:
        return frame


def histogram_equalize(frame: np.ndarray) -> np.ndarray:
    """
    Full-frame histogram equalisation (faster but less nuanced than CLAHE).
    Useful as fallback when CLAHE is too slow.
    """
    if frame is None or frame.size == 0:
        return frame
    try:
        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
    except cv2.error:
        return frame


def gamma_correction(frame: np.ndarray, gamma: float = 1.5) -> np.ndarray:
    """
    Brighten shadows using a lookup table.
    gamma > 1 → brighter;  gamma < 1 → darker.
    Extremely fast (pure LUT).
    """
    if frame is None or frame.size == 0:
        return frame
    try:
        inv_gamma = 1.0 / gamma
        table = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8
        )
        return cv2.LUT(frame, table)
    except cv2.error:
        return frame


def denoise(frame: np.ndarray) -> np.ndarray:
    """Fast Non-local Means denoising — reduces grain in high-ISO / dark frames."""
    if frame is None or frame.size == 0:
        return frame
    try:
        return cv2.fastNlMeansDenoisingColored(frame, None, 6, 6, 7, 21)
    except cv2.error:
        return frame


def enhance_frame(frame: np.ndarray, force: bool = False) -> np.ndarray:
    """
    Main enhancement pipeline.
    Auto-detects low light (when NIGHT_MODE_AUTO=True) or can be forced.

    Pipeline:  gamma lift  →  CLAHE  →  (optional denoise)
    """
    if frame is None or frame.size == 0:
        return frame

    if not force and NIGHT_MODE_AUTO and not is_low_light(frame):
        return frame          # well-lit — no processing needed

    try:
        frame = gamma_correction(frame, gamma=1.4)
        frame = apply_clahe(frame)
        # denoise() is slow; enable only if GPU is available or FPS allows:
        # frame = denoise(frame)
        return frame
    except cv2.error:
        return frame


# ── Crop helpers ─────────────────────────────────────────────

def safe_crop(
    frame: np.ndarray,
    x1: int, y1: int,
    x2: int, y2: int,
    pad: int = 8,
) -> Optional[np.ndarray]:
    """
    Crop a bounding box from a frame with optional padding.
    Returns None if the crop area is invalid.
    """
    if frame is None or frame.size == 0:
        return None

    h, w = frame.shape[:2]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    return crop if crop.size > 0 else None


def windshield_crop(
    frame: np.ndarray,
    vx1: int, vy1: int,
    vx2: int, vy2: int,
) -> Optional[np.ndarray]:
    """
    Heuristic windshield ROI from vehicle bounding box.
    Assumes windshield occupies the top ~40% of the vehicle bbox.

    Override with a proper seatbelt detection model for higher accuracy.
    """
    if frame is None or frame.size == 0:
        return None

    h, w = frame.shape[:2]
    # Clamp to frame bounds
    vx1 = max(0, min(vx1, w - 1))
    vx2 = max(0, min(vx2, w - 1))
    vy1 = max(0, min(vy1, h - 1))
    vy2 = max(0, min(vy2, h - 1))

    vh = vy2 - vy1
    if vh <= 0:
        return None
    ws_y2 = vy1 + int(vh * 0.45)
    return safe_crop(frame, vx1, vy1, vx2, ws_y2, pad=4)


def resize_for_display(frame: np.ndarray, target_width: int = 720) -> np.ndarray:
    if frame is None or frame.size == 0:
        return np.zeros((target_width, target_width, 3), dtype=np.uint8)
    try:
        h, w = frame.shape[:2]
        ratio = target_width / w
        new_h = int(h * ratio)
        return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)
    except cv2.error:
        return np.zeros((target_width, target_width, 3), dtype=np.uint8)


def overlay_text(
    frame: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    color: Tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.65,
    thickness: int = 2,
) -> np.ndarray:
    """Drop-shadow text overlay for readability on any background."""
    if frame is None or frame.size == 0:
        return frame
    try:
        font = cv2.FONT_HERSHEY_DUPLEX
        # shadow
        cv2.putText(frame, text, (pos[0]+1, pos[1]+1),
                    font, font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
        # foreground
        cv2.putText(frame, text, pos,
                    font, font_scale, color, thickness, cv2.LINE_AA)
        return frame
    except cv2.error:
        return frame
