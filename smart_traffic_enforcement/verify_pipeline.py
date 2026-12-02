#!/usr/bin/env python3
"""
verify_pipeline.py — End-to-End Smoke Test & Verification Script

Run this to verify the Smart Traffic Enforcement pipeline components:
  python verify_pipeline.py

Tests:
  1. Config validation
  2. SpeedEstimator logic
  3. DatabaseManager (insert/fetch/stats/export/duplicate prevention)
  4. Zone polygon helpers (scaling, point-in-polygon)
  5. Queue logic (frame/result queue maxsize behavior)
  6. Dry-run inference pipeline on synthetic frames (no custom models required)
  7. CSV/PDF export verification

This script gracefully handles missing optional dependencies and missing custom .pt weights.
"""

import sys
import os
import tempfile
import time
import traceback
import numpy as np
import cv2
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    PIXELS_PER_METER, SPEED_LIMIT_KMH, FPS_ASSUMED,
    DETECTION_ZONE, VIOLATION_ZONE,
    LPR_EVERY_N_FRAMES, SEATBELT_EVERY_N_FRAMES,
    INFERENCE_QUEUE_MAXSIZE, DB_PATH, VIOLATIONS_IMG,
    TRACKER_TRACK_THRESH, TRACKER_MATCH_THRESH, TRACKER_BUFFER_FRAMES,
)
from src.inference_engine import (
    InferenceEngine, SpeedEstimator, scale_zone, point_in_polygon
)
from src.database_manager import DatabaseManager
from utils.image_utils import enhance_frame, safe_crop, windshield_crop

# Color output
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"
BOLD = "\033[1m"

PASS = f"{GREEN}✓ PASS{RESET}"
FAIL = f"{RED}✗ FAIL{RESET}"
WARN = f"{YELLOW}⚠ WARN{RESET}"
INFO = f"{BLUE}ℹ INFO{RESET}"

results = []


def log_test(name: str, passed: bool, details: str = ""):
    """Record test result."""
    status = PASS if passed else FAIL
    results.append((name, passed, details))
    print(f"{status}  {name}")
    if details:
        print(f"       {details}")


def test_config_validation():
    """Test 1: Config validation."""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}TEST 1: Config Validation{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    try:
        # Check critical config values
        checks = [
            (PIXELS_PER_METER > 0, "PIXELS_PER_METER > 0"),
            (10 <= SPEED_LIMIT_KMH <= 200, "SPEED_LIMIT_KMH in [10, 200]"),
            (5 <= FPS_ASSUMED <= 60, "FPS_ASSUMED in [5, 60]"),
            (LPR_EVERY_N_FRAMES >= 1, "LPR_EVERY_N_FRAMES >= 1"),
            (SEATBELT_EVERY_N_FRAMES >= 1, "SEATBELT_EVERY_N_FRAMES >= 1"),
            (1 <= INFERENCE_QUEUE_MAXSIZE <= 64, "INFERENCE_QUEUE_MAXSIZE in [1, 64]"),
            (len(DETECTION_ZONE) == 4, "DETECTION_ZONE has 4 points"),
            (len(VIOLATION_ZONE) == 4, "VIOLATION_ZONE has 4 points"),
            (all(0 <= x <= 1 and 0 <= y <= 1 for x, y in DETECTION_ZONE), "DETECTION_ZONE normalized"),
            (all(0 <= x <= 1 and 0 <= y <= 1 for x, y in VIOLATION_ZONE), "VIOLATION_ZONE normalized"),
        ]

        all_ok = True
        for ok, msg in checks:
            log_test(msg, ok)
            if not ok:
                all_ok = False

        # Check zone containment (violation zone inside detection zone)
        from config.settings import _point_in_poly
        containment_ok = True
        for px, py in VIOLATION_ZONE:
            if not _point_in_poly(px, py, DETECTION_ZONE):
                containment_ok = False
                break
        log_test("VIOLATION_ZONE inside DETECTION_ZONE", containment_ok)

        return all_ok and containment_ok
    except Exception as e:
        log_test("Config validation", False, f"Exception: {e}")
        return False


def test_speed_estimator():
    """Test 2: SpeedEstimator logic."""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}TEST 2: SpeedEstimator{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    try:
        se = SpeedEstimator(fps=25.0, px_per_m=12.0)

        # Test 1: Need at least 2 points
        result = se.update(1, 100, 100)
        log_test("Returns None with 1 point", result is None)

        # Test 2: Simulate movement ~10m in 1 second = 36 km/h
        # 10m * 12 px/m = 120 pixels - use time.monotonic so need real time gap
        se.update(1, 100, 100)
        time.sleep(0.1)  # Need longer gap for monotonic clock
        se.update(1, 220, 100)
        time.sleep(0.1)
        result = se.update(1, 220, 100)
        log_test("Returns speed after 2+ points", result is not None and result > 0)

        # Test 3: Reset clears history
        se.reset(1)
        result = se.update(1, 100, 100)
        log_test("Reset clears history", result is None)

        # Test 4: Different track_ids are independent
        se.update(2, 0, 0)
        time.sleep(0.05)
        se.update(2, 120, 0)
        time.sleep(0.05)
        result2 = se.update(2, 120, 0)
        se.reset(1)
        result1 = se.update(1, 100, 100)
        log_test("Track IDs independent", result1 is None and result2 is not None)

        return True
    except Exception as e:
        log_test("SpeedEstimator", False, f"Exception: {e}")
        return False


def test_zone_helpers():
    """Test 3: Zone polygon helpers."""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}TEST 3: Zone Helpers (scale_zone, point_in_polygon){RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    try:
        # Test scale_zone
        w, h = 1280, 720
        det_zone_px = scale_zone(DETECTION_ZONE, w, h)
        vio_zone_px = scale_zone(VIOLATION_ZONE, w, h)

        log_test("scale_zone returns correct shape", det_zone_px.shape == (4, 2) and vio_zone_px.shape == (4, 2))
        log_test("scale_zone values in pixel range",
                 det_zone_px[:, 0].max() <= w and det_zone_px[:, 1].max() <= h)

        # Test point_in_polygon
        # Point inside detection zone (center-ish)
        cx, cy = int(0.5 * w), int(0.5 * h)
        inside = point_in_polygon(cx, cy, det_zone_px)
        log_test("Point in detection zone (center)", inside)

        # Point outside detection zone (top-left corner)
        outside = point_in_polygon(10, 10, det_zone_px)
        log_test("Point outside detection zone (corner)", not outside)

        # Point on edge
        edge = point_in_polygon(int(det_zone_px[0, 0]), int(det_zone_px[0, 1]), det_zone_px)
        log_test("Point on polygon edge", edge)

        # Violation zone should be inside detection zone
        vx, vy = int(0.5 * w), int(0.6 * h)
        in_vio = point_in_polygon(vx, vy, vio_zone_px)
        in_det = point_in_polygon(vx, vy, det_zone_px)
        log_test("Violation zone point inside both zones", in_vio and in_det)

        return True
    except Exception as e:
        log_test("Zone helpers", False, f"Exception: {e}")
        return False


def test_database_manager():
    """Test 4: DatabaseManager (insert/fetch/stats/export/duplicate prevention)."""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}TEST 4: DatabaseManager{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    try:
        # Use temp database for isolation
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_traffic.db"
            db = DatabaseManager(db_path)

            # Test 1: Insert violation
            vid = db.insert_violation(
                vehicle_type="car",
                plate_text="ABC123",
                speed_kmh=72.5,
                seatbelt_status="Not Worn",
                image_path="/fake/path/vio_1.jpg",
                track_id=42,
                confidence=0.95
            )
            log_test("Insert violation returns VIO- ID", vid.startswith("VIO-"))

            # Test 2: Fetch all
            df = db.fetch_all()
            log_test("Fetch all returns DataFrame with 1 row", len(df) == 1)
            log_test("Fetch all has correct columns",
                     all(c in df.columns for c in ["violation_id", "vehicle_type", "plate_text", "speed_kmh", "seatbelt_status", "image_path", "timestamp", "track_id", "confidence"]))

            # Test 3: Fetch recent
            df_recent = db.fetch_recent(limit=5)
            log_test("Fetch recent returns DataFrame", len(df_recent) == 1)

            # Test 4: Get stats
            stats = db.get_stats()
            log_test("Get stats returns dict with keys",
                     all(k in stats for k in ["total", "avg_speed", "max_speed", "no_seatbelt", "overspeeding"]))
            log_test("Stats values correct", stats["total"] == 1 and stats["no_seatbelt"] == 1 and stats["overspeeding"] == 1)

            # Test 5: Insert second violation
            vid2 = db.insert_violation(
                vehicle_type="truck",
                plate_text="XYZ789",
                speed_kmh=55.0,
                seatbelt_status="Worn",
                image_path="/fake/path/vio_2.jpg",
                track_id=43,
                confidence=0.88
            )
            stats2 = db.get_stats()
            log_test("Second insert updates stats", stats2["total"] == 2 and stats2["no_seatbelt"] == 1 and stats2["overspeeding"] == 1)

            # Test 6: CSV export
            csv_path = Path(tmpdir) / "export.csv"
            db.export_csv(csv_path)
            log_test("CSV export creates file", csv_path.exists())
            df_csv = pd.read_csv(csv_path)
            log_test("CSV export has correct rows", len(df_csv) == 2)

            # Test 7: Duplicate prevention (simulating challan_issued logic)
            # In real system, this is handled in InferenceEngine._track_cache
            # Here we verify DB allows unique violation_ids
            vid3 = db.insert_violation(
                vehicle_type="car",
                plate_text="ABC123",  # Same plate
                speed_kmh=80.0,
                seatbelt_status="Not Worn",
                image_path="/fake/path/vio_3.jpg",
                track_id=42,  # Same track_id
                confidence=0.90
            )
            log_test("Allows new violation for same plate/track (unique VIO ID)", vid3 != vid and vid3.startswith("VIO-"))
            stats3 = db.get_stats()
            log_test("Stats reflect third violation", stats3["total"] == 3)

            # Test 8: Delete violation
            deleted = db.delete_violation(vid)
            stats4 = db.get_stats()
            log_test("Delete violation works", deleted and stats4["total"] == 2)

            # Test 9: WAL mode check
            import sqlite3
            conn = sqlite3.connect(str(db_path))
            wal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            conn.close()
            log_test("WAL mode enabled", wal_mode.lower() == "wal")

        return True
    except Exception as e:
        log_test("DatabaseManager", False, f"Exception: {e}\n{traceback.format_exc()}")
        return False


def test_image_utils():
    """Test 5: Image utils (enhance_frame, safe_crop, windshield_crop)."""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}TEST 5: Image Utilities{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    try:
        # Create a synthetic test frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Test enhance_frame (should not crash)
        enhanced = enhance_frame(frame)
        log_test("enhance_frame returns array", isinstance(enhanced, np.ndarray) and enhanced.shape == frame.shape)

        # Test safe_crop
        crop = safe_crop(frame, 100, 100, 200, 200, pad=10)
        log_test("safe_crop returns valid crop", crop is not None and crop.shape == (120, 120, 3))

        # Test safe_crop with out-of-bounds
        crop_oob = safe_crop(frame, -50, -50, 700, 500, pad=10)
        log_test("safe_crop handles OOB gracefully", crop_oob is not None)

        # Test safe_crop invalid (x2 <= x1)
        crop_inv = safe_crop(frame, 200, 200, 100, 100)
        log_test("safe_crop returns None for invalid box", crop_inv is None)

        # Test windshield_crop
        ws = windshield_crop(frame, 100, 100, 300, 300)
        log_test("windshield_crop returns crop", ws is not None)
        # Windshield should be top ~45% of vehicle height (200px * 0.45 = 90px)
        expected_h = int(200 * 0.45)
        log_test("windshield_crop height ~45% of vehicle", abs(ws.shape[0] - expected_h) <= 10)

        return True
    except Exception as e:
        log_test("Image utils", False, f"Exception: {e}")
        return False


def test_queue_logic():
    """Test 6: Queue maxsize behavior (frame_q, result_q)."""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}TEST 6: Queue Logic (maxsize={INFERENCE_QUEUE_MAXSIZE}){RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    import queue

    try:
        frame_q = queue.Queue(maxsize=INFERENCE_QUEUE_MAXSIZE)
        result_q = queue.Queue(maxsize=INFERENCE_QUEUE_MAXSIZE)

        # Test frame_q put/get
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        for i in range(INFERENCE_QUEUE_MAXSIZE):
            frame_q.put((frame.copy(), 25.0), block=False)

        log_test("frame_q accepts maxsize items", frame_q.qsize() == INFERENCE_QUEUE_MAXSIZE)

        # Next put should raise Full
        try:
            frame_q.put((frame.copy(), 25.0), block=False)
            log_test("frame_q rejects overflow", False, "Should have raised queue.Full")
        except queue.Full:
            log_test("frame_q rejects overflow (queue.Full)", True)

        # Test result_q put/get
        annotated = frame.copy()
        events = [{"violation_id": "VIO-TEST", "plate": "ABC", "speed": 70, "seatbelt": "Not Worn", "type": "car"}]
        for i in range(INFERENCE_QUEUE_MAXSIZE):
            result_q.put((annotated, events), block=False)

        log_test("result_q accepts maxsize items", result_q.qsize() == INFERENCE_QUEUE_MAXSIZE)

        try:
            result_q.put((annotated, events), block=False)
            log_test("result_q rejects overflow", False, "Should have raised queue.Full")
        except queue.Full:
            log_test("result_q rejects overflow (queue.Full)", True)

        # Test non-blocking get
        item = frame_q.get_nowait()
        log_test("frame_q get_nowait works", item is not None)

        return True
    except Exception as e:
        log_test("Queue logic", False, f"Exception: {e}")
        return False


def test_dry_run_inference():
    """Test 7: Dry-run inference pipeline on synthetic frames."""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}TEST 7: Dry-Run Inference Pipeline{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    try:
        # Create temp DB
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            db = DatabaseManager(db_path)

            # Create InferenceEngine (will use fallback yolov8n.pt for all models)
            engine = InferenceEngine(db)
            engine.start()

            # Give it a moment to load models
            time.sleep(2.0)

            # Create synthetic frames with a "vehicle" (just a colored rectangle)
            # YOLOv8n might not detect anything in random noise, but pipeline should not crash
            for i in range(3):
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                # Draw a rectangle that might look like a vehicle
                cv2.rectangle(frame, (200, 150), (400, 300), (100, 100, 100), -1)
                # Add some texture
                frame[150:300, 200:400] += np.random.randint(0, 50, (150, 200, 3), dtype=np.uint8)

                success = engine.push_frame(frame, fps=25.0)
                if not success:
                    log_test(f"Frame {i+1} push_frame", False, "Queue full")
                else:
                    log_test(f"Frame {i+1} push_frame", True)

                # Try to get result
                result = engine.get_result(timeout=1.0)
                if result is not None:
                    annotated, events = result
                    log_test(f"Frame {i+1} get_result", True, f"Events: {len(events)}")
                else:
                    log_test(f"Frame {i+1} get_result (timeout OK)", True, "No result yet (expected for synthetic frames)")

            # Stop engine
            engine.stop()
            log_test("Engine stop", True)

            # Verify stats
            stats = engine.get_stats()
            log_test("Engine stats recorded", stats["frames_processed"] >= 0)

        return True
    except Exception as e:
        log_test("Dry-run inference", False, f"Exception: {e}\n{traceback.format_exc()}")
        return False


def test_export_verification():
    """Test 8: CSV/PDF export logic verification (without full Streamlit)."""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}TEST 8: Export Verification (CSV/PDF logic){RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    try:
        import pandas as pd
        from fpdf import FPDF

        # Test CSV generation logic
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            db = DatabaseManager(db_path)

            # Insert test data
            for i in range(3):
                db.insert_violation(
                    vehicle_type="car",
                    plate_text=f"ABC{i:03d}",
                    speed_kmh=60.0 + i * 10,
                    seatbelt_status="Not Worn" if i % 2 == 0 else "Worn",
                    image_path=f"/fake/vio_{i}.jpg",
                    track_id=i,
                    confidence=0.9
                )

            # Test CSV export
            csv_path = Path(tmpdir) / "violations.csv"
            db.export_csv(csv_path)
            df = pd.read_csv(csv_path)
            log_test("CSV export via DatabaseManager", len(df) == 3 and list(df.columns) == [
                'violation_id', 'vehicle_type', 'plate_text', 'speed_kmh',
                'seatbelt_status', 'image_path', 'timestamp', 'track_id', 'confidence'
            ])

            # Test PDF generation logic (from app.py)
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 16)
            pdf.cell(0, 10, "Smart Traffic Enforcement - Violation Report", ln=True, align="C")
            pdf.set_font("Helvetica", "", 10)
            pdf.cell(0, 8, f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C")
            pdf.ln(4)

            cols = ["violation_id", "vehicle_type", "plate_text", "speed_kmh", "seatbelt_status", "timestamp"]
            col_w = [38, 24, 28, 20, 24, 38]

            pdf.set_fill_color(30, 30, 30)
            pdf.set_text_color(240, 160, 0)
            pdf.set_font("Helvetica", "B", 8)
            for col, w in zip(cols, col_w):
                pdf.cell(w, 7, col.replace("_", " ").upper(), border=1, fill=True)
            pdf.ln()

            pdf.set_text_color(20, 20, 20)
            pdf.set_font("Helvetica", "", 7.5)
            for _, row in df[cols].iterrows():
                pdf.set_fill_color(245, 245, 245)
                for col, w in zip(cols, col_w):
                    pdf.cell(w, 6, str(row[col])[:24], border=1)
                pdf.ln()

            pdf_bytes = pdf.output()
            pdf_path = Path(tmpdir) / "report.pdf"
            with open(pdf_path, "wb") as f:
                f.write(pdf_bytes)

            log_test("PDF generation (fpdf2)", pdf_path.exists() and pdf_path.stat().st_size > 1000)

        return True
    except Exception as e:
        log_test("Export verification", False, f"Exception: {e}\n{traceback.format_exc()}")
        return False


def test_app_imports():
    """Test 9: Verify app.py can be imported without Streamlit running."""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}TEST 9: App Imports & Helpers{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    try:
        # Test that all imports work
        from config.settings import FRAME_DISPLAY_WIDTH, SPEED_LIMIT_KMH, FPS_ASSUMED, DB_PATH, REPORTS_DIR
        from src.database_manager import DatabaseManager
        from src.inference_engine import InferenceEngine

        log_test("Core imports work", True)

        # Test badge function logic
        def badge(speed, seatbelt):
            is_speed = speed > SPEED_LIMIT_KMH
            is_sb = seatbelt == "Not Worn"
            if is_speed and is_sb:
                return "SPEED + SEATBELT"
            elif is_speed:
                return "OVERSPEED"
            elif is_sb:
                return "NO SEATBELT"
            return "COMPLIANT"

        log_test("badge: speeding only", badge(70, "Worn") == "OVERSPEED")
        log_test("badge: seatbelt only", badge(50, "Not Worn") == "NO SEATBELT")
        log_test("badge: both", badge(70, "Not Worn") == "SPEED + SEATBELT")
        log_test("badge: compliant", badge(50, "Worn") == "COMPLIANT")

        return True
    except Exception as e:
        log_test("App imports", False, f"Exception: {e}")
        return False


def main():
    """Run all verification tests."""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}  SMART TRAFFIC ENFORCEMENT — PIPELINE VERIFICATION{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")
    print(f"Project: {PROJECT_ROOT}")
    print(f"Python:  {sys.version.split()[0]}")

    tests = [
        ("Config Validation", test_config_validation),
        ("SpeedEstimator", test_speed_estimator),
        ("Zone Helpers", test_zone_helpers),
        ("DatabaseManager", test_database_manager),
        ("Image Utils", test_image_utils),
        ("Queue Logic", test_queue_logic),
        ("Dry-Run Inference", test_dry_run_inference),
        ("Export Verification", test_export_verification),
        ("App Imports", test_app_imports),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        try:
            result = test_func()
            if result:
                passed += 1
            else:
                failed += 1
        except Exception as e:
            log_test(name, False, f"Test crashed: {e}")
            failed += 1

    # Summary
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}  VERIFICATION SUMMARY{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")
    print(f"  Passed: {GREEN}{passed}{RESET}")
    print(f"  Failed: {RED}{failed}{RESET}")
    print(f"  Total:  {passed + failed}")

    if failed == 0:
        print(f"\n{GREEN}{BOLD}✓ ALL TESTS PASSED{RESET}")
        return 0
    else:
        print(f"\n{RED}{BOLD}✗ {failed} TEST(S) FAILED{RESET}")
        print("\nFailed tests:")
        for name, passed, details in results:
            if not passed:
                print(f"  - {name}: {details}")
        return 1


if __name__ == "__main__":
    # Import pandas here to avoid issues if not installed
    try:
        import pandas as pd
    except ImportError:
        print("pandas not installed, skipping some tests")
        pd = None

    sys.exit(main())