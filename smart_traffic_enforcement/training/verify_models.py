#!/usr/bin/env python3
"""
verify_models.py — Verify LPRProcessor and SeatbeltDetector on sample images/crops

Usage:
    python verify_models.py --lpr-image /path/to/vehicle_crop.jpg
    python verify_models.py --seatbelt-image /path/to/windshield_crop.jpg
    python verify_models.py --video /path/to/video.mp4 --frames 10
    python verify_models.py --webcam --frames 20

This script tests the actual inference pipeline components directly.
"""

import argparse
import sys
import cv2
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    LPR_MODEL, SEATBELT_MODEL, LPR_CONF, SEATBELT_CONF, OCR_MIN_CONF,
    VEHICLE_MODEL, VEHICLE_CONF, VEHICLE_CLASSES
)
from src.inference_engine import LPRProcessor, SeatbeltDetector, SpeedEstimator
from utils.image_utils import safe_crop, windshield_crop, enhance_frame
from loguru import logger


def test_lpr_on_image(image_path: str, show_steps: bool = False):
    """Test LPRProcessor on a vehicle crop image."""
    print(f"\n{'='*60}")
    print(f"  Testing LPR on: {image_path}")
    print(f"{'='*60}")

    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Could not read image: {image_path}")
        return False

    print(f"Input shape: {img.shape}")

    # Initialize LPR processor
    lpr = LPRProcessor()
    model_type = "custom" if lpr.is_custom_model() else "fallback (yolov8n.pt)"
    print(f"Model: {model_type}")

    # Run LPR
    plate_text, confidence = lpr.run(img)

    print(f"\nResult:")
    print(f"  Plate text:  '{plate_text}'")
    print(f"  Confidence:  {confidence:.3f}")

    if show_steps:
        # Show intermediate steps
        print("\nIntermediate steps:")
        # This would require exposing internal methods; for now just show result
        pass

    return plate_text not in ("UNKNOWN", "ERROR", "")


def test_seatbelt_on_image(image_path: str, show_steps: bool = False):
    """Test SeatbeltDetector on a windshield crop image."""
    print(f"\n{'='*60}")
    print(f"  Testing Seatbelt on: {image_path}")
    print(f"{'='*60}")

    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Could not read image: {image_path}")
        return False

    print(f"Input shape: {img.shape}")

    # Initialize seatbelt detector
    sb = SeatbeltDetector()
    model_type = "custom" if sb.is_custom_model() else "fallback (yolov8n.pt)"
    print(f"Model: {model_type}")

    # Run seatbelt detection
    status, confidence = sb.run(img)

    print(f"\nResult:")
    print(f"  Status:      {status}")
    print(f"  Confidence:  {confidence:.3f}")

    return status != "Unknown"


def test_full_pipeline_on_video(video_path: str, max_frames: int = 10):
    """Test full pipeline on video frames."""
    print(f"\n{'='*60}")
    print(f"  Testing full pipeline on video: {video_path}")
    print(f"{'='*60}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {total_frames} frames @ {fps:.1f} FPS")

    # Initialize components
    lpr = LPRProcessor()
    sb = SeatbeltDetector()
    speed_est = SpeedEstimator(fps=fps)

    from ultralytics import YOLO
    import supervision as sv
    from config.settings import (
        TRACKER_TRACK_THRESH, TRACKER_MATCH_THRESH, TRACKER_BUFFER_FRAMES
    )

    vehicle_model = YOLO(str(VEHICLE_MODEL) if VEHICLE_MODEL.exists() else "yolov8n.pt")
    tracker = sv.ByteTrack(
        track_activation_threshold=TRACKER_TRACK_THRESH,
        lost_track_buffer=TRACKER_BUFFER_FRAMES,
        minimum_matching_threshold=TRACKER_MATCH_THRESH,
    )

    frame_count = 0
    detections_count = 0
    lpr_count = 0
    seatbelt_count = 0

    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Enhance
        enhanced = enhance_frame(frame)

        # Vehicle detection
        results = vehicle_model.predict(
            enhanced, conf=VEHICLE_CONF, classes=VEHICLE_CLASSES, verbose=False
        )[0]
        detections = sv.Detections.from_ultralytics(results)
        detections = tracker.update_with_detections(detections)

        if len(detections) > 0:
            detections_count += 1
            for xyxy, _, conf, cls_id, track_id, _ in detections:
                if track_id is None:
                    continue
                track_id = int(track_id)
                x1, y1, x2, y2 = map(int, xyxy)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                # Speed
                speed = speed_est.update(track_id, cx, cy) or 0.0

                # LPR every 3 frames
                if frame_count % 3 == 0:
                    lpr_count += 1
                    vehicle_crop = safe_crop(enhanced, x1, y1, x2, y2)
                    if vehicle_crop is not None:
                        plate, p_conf = lpr.run(vehicle_crop)
                        print(f"  Frame {frame_count}: ID={track_id} Plate='{plate}' ({p_conf:.3f})")

                # Seatbelt every 5 frames
                if frame_count % 5 == 0:
                    seatbelt_count += 1
                    ws_crop = windshield_crop(enhanced, x1, y1, x2, y2)
                    if ws_crop is not None:
                        status, s_conf = sb.run(ws_crop)
                        print(f"  Frame {frame_count}: ID={track_id} Seatbelt={status} ({s_conf:.3f})")

    cap.release()

    print(f"\nSummary:")
    print(f"  Frames processed:    {frame_count}")
    print(f"  Frames with vehicles: {detections_count}")
    print(f"  LPR calls:           {lpr_count}")
    print(f"  Seatbelt calls:      {seatbelt_count}")

    return True


def test_webcam(max_frames: int = 20):
    """Test on live webcam."""
    print(f"\n{'='*60}")
    print(f"  Testing on webcam (max {max_frames} frames)")
    print(f"{'='*60}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam")
        return False

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

    # Initialize
    lpr = LPRProcessor()
    sb = SeatbeltDetector()
    speed_est = SpeedEstimator()

    from ultralytics import YOLO
    import supervision as sv
    from config.settings import (
        TRACKER_TRACK_THRESH, TRACKER_MATCH_THRESH, TRACKER_BUFFER_FRAMES
    )

    vehicle_model = YOLO(str(VEHICLE_MODEL) if VEHICLE_MODEL.exists() else "yolov8n.pt")
    tracker = sv.ByteTrack(
        track_activation_threshold=TRACKER_TRACK_THRESH,
        lost_track_buffer=TRACKER_BUFFER_FRAMES,
        minimum_matching_threshold=TRACKER_MATCH_THRESH,
    )

    frame_count = 0

    try:
        while frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            enhanced = enhance_frame(frame)

            results = vehicle_model.predict(
                enhanced, conf=VEHICLE_CONF, classes=VEHICLE_CLASSES, verbose=False
            )[0]
            detections = sv.Detections.from_ultralytics(results)
            detections = tracker.update_with_detections(detections)

            if len(detections) > 0:
                for xyxy, _, conf, cls_id, track_id, _ in detections:
                    if track_id is None:
                        continue
                    track_id = int(track_id)
                    x1, y1, x2, y2 = map(int, xyxy)
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    speed = speed_est.update(track_id, cx, cy) or 0.0

                    if frame_count % 3 == 0:
                        vehicle_crop = safe_crop(enhanced, x1, y1, x2, y2)
                        if vehicle_crop is not None:
                            plate, p_conf = lpr.run(vehicle_crop)
                            print(f"Frame {frame_count}: ID={track_id} Plate='{plate}' Speed={speed:.1f} km/h")

                    if frame_count % 5 == 0:
                        ws_crop = windshield_crop(enhanced, x1, y1, x2, y2)
                        if ws_crop is not None:
                            status, s_conf = sb.run(ws_crop)
                            print(f"Frame {frame_count}: ID={track_id} Seatbelt={status}")

            # Show frame
            cv2.imshow("Verification", enhanced)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nProcessed {frame_count} frames")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Verify LPR and Seatbelt models on sample data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test LPR on a vehicle crop image
  python verify_models.py --lpr-image samples/vehicle_crop.jpg

  # Test seatbelt on windshield crop
  python verify_models.py --seatbelt-image samples/windshield_crop.jpg

  # Test full pipeline on video
  python verify_models.py --video samples/traffic.mp4 --frames 20

  # Test on webcam
  python verify_models.py --webcam --frames 30
        """
    )

    parser.add_argument("--lpr-image", type=str, help="Test LPR on vehicle crop image")
    parser.add_argument("--seatbelt-image", type=str, help="Test seatbelt on windshield crop image")
    parser.add_argument("--video", type=str, help="Test full pipeline on video file")
    parser.add_argument("--webcam", action="store_true", help="Test on live webcam")
    parser.add_argument("--frames", type=int, default=10, help="Max frames for video/webcam test")
    parser.add_argument("--show-steps", action="store_true", help="Show intermediate processing steps")

    args = parser.parse_args()

    if not (args.lpr_image or args.seatbelt_image or args.video or args.webcam):
        parser.print_help()
        return

    success = True

    if args.lpr_image:
        success &= test_lpr_on_image(args.lpr_image, args.show_steps)

    if args.seatbelt_image:
        success &= test_seatbelt_on_image(args.seatbelt_image, args.show_steps)

    if args.video:
        success &= test_full_pipeline_on_video(args.video, args.frames)

    if args.webcam:
        success &= test_webcam(args.frames)

    if success:
        print("\n✅ All verification tests passed!")
        sys.exit(0)
    else:
        print("\n❌ Some verification tests failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()