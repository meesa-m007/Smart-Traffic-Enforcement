# src/inference_engine.py
# ============================================================
#  Smart Traffic Enforcement — Inference Engine
#  Multi-threaded 3-model pipeline:
#    [YOLOv8 + ByteTrack] → [LPR YOLO + EasyOCR] → [Seatbelt YOLO]
# ============================================================
import threading
import queue
import time
import traceback
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import easyocr
from ultralytics import YOLO
import supervision as sv
from loguru import logger

from config.settings import (
    VEHICLE_MODEL, LPR_MODEL, SEATBELT_MODEL,
    VEHICLE_CONF, LPR_CONF, SEATBELT_CONF, OCR_MIN_CONF,
    VEHICLE_CLASSES, DETECTION_ZONE, VIOLATION_ZONE,
    PIXELS_PER_METER, SPEED_LIMIT_KMH, FPS_ASSUMED,
    LPR_EVERY_N_FRAMES, SEATBELT_EVERY_N_FRAMES,
    INFERENCE_QUEUE_MAXSIZE, VIOLATIONS_IMG,
    TRACKER_TRACK_THRESH, TRACKER_MATCH_THRESH, TRACKER_BUFFER_FRAMES,
)
from utils.image_utils import (
    enhance_frame, safe_crop, windshield_crop, overlay_text
)
from src.database_manager import DatabaseManager


# ── Zone polygon helper ───────────────────────────────────────

def scale_zone(norm_pts: List[Tuple], w: int, h: int) -> np.ndarray:
    return np.array([(int(x * w), int(y * h)) for x, y in norm_pts], dtype=np.int32)


def point_in_polygon(px: int, py: int, polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon, (float(px), float(py)), False) >= 0


# ── Speed estimation ──────────────────────────────────────────

class SpeedEstimator:
    """Tracks centroid history per track_id and estimates km/h."""

    def __init__(self, fps: float = FPS_ASSUMED, px_per_m: float = PIXELS_PER_METER):
        self.fps      = fps
        self.px_per_m = px_per_m
        self._history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=10))

    def update(self, track_id: int, cx: int, cy: int) -> Optional[float]:
        ts = time.time()
        self._history[track_id].append((cx, cy, ts))
        hist = self._history[track_id]

        if len(hist) < 2:
            return None

        (x0, y0, t0), (x1, y1, t1) = hist[0], hist[-1]
        dt = t1 - t0
        if dt < 0.05:       # avoid division by near-zero
            return None

        px_dist  = np.hypot(x1 - x0, y1 - y0)
        metres   = px_dist / self.px_per_m
        speed_ms = metres / dt
        return round(speed_ms * 3.6, 1)   # → km/h

    def reset(self, track_id: int):
        self._history.pop(track_id, None)


# ── LPR (License Plate Recognition) ──────────────────────────

class LPRProcessor:
    """YOLO crop detector + EasyOCR reader."""

    def __init__(self):
        self._ocr    : Optional[easyocr.Reader] = None
        self._model  : Optional[YOLO]           = None
        self._lock   = threading.Lock()

    def _lazy_load(self):
        if self._model is None:
            logger.info("Loading LPR model…")
            model_path = str(LPR_MODEL) if LPR_MODEL.exists() else "yolov8n.pt"
            self._model = YOLO(model_path)
            logger.success("LPR model ready.")
        if self._ocr is None:
            logger.info("Loading EasyOCR (first run downloads ~300 MB)…")
            self._ocr = easyocr.Reader(["en"], gpu=False)
            logger.success("EasyOCR ready.")

    def run(self, vehicle_crop: np.ndarray) -> Tuple[str, float]:
        """
        Returns (plate_text, confidence).
        Falls back to ("UNKNOWN", 0.0) on any failure.
        """
        try:
            with self._lock:
                self._lazy_load()

            # ── Step 1: detect plate region inside vehicle crop ──
            results = self._model.predict(
                vehicle_crop,
                conf=LPR_CONF,
                verbose=False,
                classes=None,   # LPR model has a single 'plate' class
            )
            boxes = results[0].boxes if results else []

            plate_crop = vehicle_crop  # fallback: OCR entire crop
            if boxes and len(boxes) > 0:
                b         = boxes[0].xyxy[0].cpu().numpy().astype(int)
                plate_crop = safe_crop(vehicle_crop, b[0], b[1], b[2], b[3], pad=4)
                if plate_crop is None:
                    plate_crop = vehicle_crop

            # ── Step 2: enhance for OCR ──────────────────────────
            gray  = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
            gray  = cv2.resize(gray, None, fx=2.5, fy=2.5,
                               interpolation=cv2.INTER_CUBIC)
            gray  = cv2.GaussianBlur(gray, (3, 3), 0)
            _, th = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            # ── Step 3: OCR ──────────────────────────────────────
            ocr_results = self._ocr.readtext(th, detail=1)

            if not ocr_results:
                return ("UNKNOWN", 0.0)

            # Keep characters that pass the confidence threshold
            chars   = []
            avg_conf = 0.0
            for (_bbox, text, conf) in ocr_results:
                if conf >= OCR_MIN_CONF:
                    cleaned = "".join(c for c in text.upper() if c.isalnum())
                    chars.append(cleaned)
                    avg_conf += conf

            plate_text = " ".join(chars) if chars else "UNKNOWN"
            final_conf = round(avg_conf / max(len(chars), 1), 3)
            return (plate_text, final_conf)

        except Exception as exc:
            logger.warning(f"LPR error: {exc}")
            return ("ERROR", 0.0)


# ── Seatbelt Detector ────────────────────────────────────────

class SeatbeltDetector:
    """Windshield ROI crop → YOLO seatbelt classification."""

    LABELS = {0: "Worn", 1: "Not Worn"}

    def __init__(self):
        self._model: Optional[YOLO] = None
        self._lock  = threading.Lock()

    def _lazy_load(self):
        if self._model is None:
            logger.info("Loading Seatbelt model…")
            model_path = str(SEATBELT_MODEL) if SEATBELT_MODEL.exists() else "yolov8n.pt"
            self._model = YOLO(model_path)
            logger.success("Seatbelt model ready.")

    def run(self, windshield_crop: np.ndarray) -> Tuple[str, float]:
        try:
            with self._lock:
                self._lazy_load()

            results = self._model.predict(
                windshield_crop,
                conf=SEATBELT_CONF,
                verbose=False,
            )
            boxes = results[0].boxes if results else []
            if not boxes or len(boxes) == 0:
                return ("Unknown", 0.0)

            b       = boxes[0]
            cls_id  = int(b.cls[0])
            conf    = float(b.conf[0])
            label   = self.LABELS.get(cls_id, "Unknown")
            return (label, round(conf, 3))

        except Exception as exc:
            logger.warning(f"Seatbelt detection error: {exc}")
            return ("Unknown", 0.0)


# ── Main Inference Engine ─────────────────────────────────────

class InferenceEngine:
    """
    Orchestrates the full 3-model pipeline in a background thread.

    Architecture:
      Main thread   → reads frames, draws UI
      Worker thread → runs heavy AI inference
      Shared queue  → passes frames in; passes annotated frames + events out
    """

    def __init__(self, db: DatabaseManager):
        self.db            = db
        self.lpr           = LPRProcessor()
        self.seatbelt      = SeatbeltDetector()
        self.speed_est     = SpeedEstimator()

        # Thread-safe queues
        self._frame_q : queue.Queue = queue.Queue(maxsize=INFERENCE_QUEUE_MAXSIZE)
        self._result_q: queue.Queue = queue.Queue(maxsize=INFERENCE_QUEUE_MAXSIZE)

        # State
        self._running       = False
        self._frame_count   = 0
        self._worker_thread : Optional[threading.Thread] = None
        self._fps           = FPS_ASSUMED

        # Per-track cache: last known plate, seatbelt, speed
        self._track_cache: Dict[int, Dict] = {}

        # Models (lazy-loaded in worker thread)
        self._vehicle_model : Optional[YOLO] = None
        self._tracker       : Optional[sv.ByteTrack] = None

    # ── Public control ────────────────────────────────────────

    def start(self):
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._inference_loop, daemon=True
        )
        self._worker_thread.start()
        logger.info("InferenceEngine worker thread started.")

    def stop(self):
        self._running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=5)
        logger.info("InferenceEngine stopped.")

    def push_frame(self, frame: np.ndarray, fps: float = FPS_ASSUMED) -> bool:
        """Non-blocking push. Returns False if queue is full (drop frame)."""
        self._fps = fps
        try:
            self._frame_q.put_nowait((frame.copy(), fps))
            return True
        except queue.Full:
            return False

    def get_result(self, timeout: float = 0.05) -> Optional[Tuple]:
        """
        Returns (annotated_frame, events_list) or None if nothing ready.
        events_list: List[dict] of new violations detected this frame.
        """
        try:
            return self._result_q.get(timeout=timeout)
        except queue.Empty:
            return None

    # ── Worker loop ───────────────────────────────────────────

    def _inference_loop(self):
        self._load_vehicle_model()

        while self._running:
            try:
                frame, fps = self._frame_q.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                annotated, events = self._process_frame(frame, fps)
                try:
                    self._result_q.put_nowait((annotated, events))
                except queue.Full:
                    pass   # UI too slow — drop oldest result
            except Exception:
                logger.error(traceback.format_exc())

    def _load_vehicle_model(self):
        logger.info("Loading vehicle detection model…")
        model_path = str(VEHICLE_MODEL) if VEHICLE_MODEL.exists() else "yolov8n.pt"
        self._vehicle_model = YOLO(model_path)
        self._tracker = sv.ByteTrack(
            track_activation_threshold=TRACKER_TRACK_THRESH,
            lost_track_buffer=TRACKER_BUFFER_FRAMES,
            minimum_matching_threshold=TRACKER_MATCH_THRESH,
        )
        logger.success("Vehicle model + ByteTrack ready.")

    # ── Core frame processing ─────────────────────────────────

    def _process_frame(
        self, frame: np.ndarray, fps: float
    ) -> Tuple[np.ndarray, List[Dict]]:

        self._frame_count += 1
        h, w = frame.shape[:2]

        # ── 0. Low-light enhancement ──────────────────────────
        enhanced = enhance_frame(frame)

        # ── 1. Compute zone polygons ──────────────────────────
        det_zone = scale_zone(DETECTION_ZONE, w, h)
        vio_zone = scale_zone(VIOLATION_ZONE, w, h)

        # ── 2. Vehicle detection + tracking ───────────────────
        det_results = self._vehicle_model.predict(
            enhanced,
            conf=VEHICLE_CONF,
            classes=VEHICLE_CLASSES,
            verbose=False,
        )[0]

        detections = sv.Detections.from_ultralytics(det_results)
        detections = self._tracker.update_with_detections(detections)

        events: List[Dict] = []
        annotated = enhanced.copy()

        # ── 3. Draw zones ──────────────────────────────────────
        self._draw_zones(annotated, det_zone, vio_zone)

        # ── 4. Per-vehicle processing ──────────────────────────
        for i, (xyxy, _, conf, cls_id, track_id, _) in enumerate(detections):
            if track_id is None:
                continue

            track_id = int(track_id)
            x1, y1, x2, y2 = map(int, xyxy)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Check zone membership
            in_det_zone = point_in_polygon(cx, cy, det_zone)
            in_vio_zone = point_in_polygon(cx, cy, vio_zone)

            # Speed estimate
            speed = self.speed_est.update(track_id, cx, cy) or 0.0

            # Init cache entry
            if track_id not in self._track_cache:
                self._track_cache[track_id] = {
                    "plate": "—", "seatbelt": "Unknown",
                    "speed": 0.0, "challan_issued": False
                }

            cache = self._track_cache[track_id]
            cache["speed"] = speed

            # ── LPR (every N frames, only inside detection zone) ──
            if in_det_zone and (self._frame_count % LPR_EVERY_N_FRAMES == 0):
                vehicle_crop = safe_crop(enhanced, x1, y1, x2, y2)
                if vehicle_crop is not None:
                    plate, _ = self.lpr.run(vehicle_crop)
                    if plate not in ("UNKNOWN", "ERROR", ""):
                        cache["plate"] = plate

            # ── Seatbelt (every N frames, only inside detection zone) ──
            if in_det_zone and (self._frame_count % SEATBELT_EVERY_N_FRAMES == 0):
                ws_crop = windshield_crop(enhanced, x1, y1, x2, y2)
                if ws_crop is not None:
                    sb_status, _ = self.seatbelt.run(ws_crop)
                    cache["seatbelt"] = sb_status

            # ── Violation check & challan ──────────────────────
            is_speeding    = speed > SPEED_LIMIT_KMH
            no_seatbelt    = cache["seatbelt"] == "Not Worn"
            is_violation   = in_vio_zone and (is_speeding or no_seatbelt)

            if is_violation and not cache["challan_issued"]:
                cache["challan_issued"] = True
                img_path = self._save_violation_image(frame, x1, y1, x2, y2, track_id)
                vehicle_type = det_results.names.get(int(cls_id), "Vehicle")

                vid = self.db.insert_violation(
                    vehicle_type=vehicle_type,
                    plate_text=cache["plate"],
                    speed_kmh=speed,
                    seatbelt_status=cache["seatbelt"],
                    image_path=str(img_path),
                    track_id=track_id,
                    confidence=float(conf),
                )
                events.append({
                    "violation_id": vid,
                    "plate": cache["plate"],
                    "speed": speed,
                    "seatbelt": cache["seatbelt"],
                    "type": vehicle_type,
                })

            # ── Draw bounding box & overlay ────────────────────
            box_color = (0, 0, 255) if is_violation else (
                         (0, 165, 255) if in_det_zone else (0, 255, 0))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

            # Label strip
            label  = (f"ID:{track_id} | {cache['plate']} | "
                      f"{speed:.0f} km/h | SB:{cache['seatbelt']}")
            overlay_text(annotated, label, (x1, y1 - 8),
                         color=box_color, font_scale=0.52)

        # ── Frame counter ──────────────────────────────────────
        overlay_text(annotated, f"Frame: {self._frame_count} | FPS: {fps:.1f}",
                     (8, 22), color=(200, 200, 200), font_scale=0.55)

        return annotated, events

    # ── Helpers ───────────────────────────────────────────────

    def _save_violation_image(
        self, frame: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        track_id: int,
    ) -> Path:
        ts   = time.strftime("%Y%m%d_%H%M%S")
        name = f"vio_track{track_id}_{ts}.jpg"
        path = VIOLATIONS_IMG / name

        h, w = frame.shape[:2]
        pad  = 20
        crop = frame[
            max(0, y1-pad):min(h, y2+pad),
            max(0, x1-pad):min(w, x2+pad)
        ]
        cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return path

    @staticmethod
    def _draw_zones(
        frame: np.ndarray,
        det_zone: np.ndarray,
        vio_zone: np.ndarray,
    ):
        overlay = frame.copy()

        # Detection zone — blue, semi-transparent
        cv2.fillPoly(overlay, [det_zone], (255, 140, 0))
        cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
        cv2.polylines(frame, [det_zone], True, (255, 140, 0), 2, cv2.LINE_AA)
        overlay_text(frame, "DETECTION ZONE", tuple(det_zone[0]),
                     color=(255, 180, 0), font_scale=0.55)

        # Violation zone — red, semi-transparent
        overlay2 = frame.copy()
        cv2.fillPoly(overlay2, [vio_zone], (0, 0, 220))
        cv2.addWeighted(overlay2, 0.15, frame, 0.85, 0, frame)
        cv2.polylines(frame, [vio_zone], True, (0, 0, 255), 2, cv2.LINE_AA)
        overlay_text(frame, "VIOLATION ZONE", tuple(vio_zone[0]),
                     color=(60, 60, 255), font_scale=0.55)
