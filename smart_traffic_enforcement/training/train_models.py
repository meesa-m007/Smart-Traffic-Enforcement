#!/usr/bin/env python3
"""
train_models.py — Training helper for Smart Traffic Enforcement custom models

Usage:
    python train_models.py --task lpr [--epochs 100] [--imgsz 640] [--batch 16]
    python train_models.py --task seatbelt [--epochs 100] [--imgsz 640] [--batch 16]
    python train_models.py --task both [--epochs 100]

This script wraps Ultralytics YOLO training with proper paths and logging.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_training(task: str, epochs: int, imgsz: int, batch: int, device: str, project: str, name: str):
    """Run YOLO training for specified task."""

    # Paths
    repo_root = Path(__file__).resolve().parent.parent
    training_dir = repo_root / "training"

    if task == "lpr":
        data_yaml = training_dir / "lpr_dataset.yaml"
        model_name = "lpr_yolov8"
        default_name = "lpr_train"
    elif task == "seatbelt":
        data_yaml = training_dir / "seatbelt_dataset.yaml"
        model_name = "seatbelt_yolov8"
        default_name = "seatbelt_train"
    else:
        raise ValueError(f"Unknown task: {task}")

    if not data_yaml.exists():
        print(f"❌ Dataset config not found: {data_yaml}")
        print(f"   Please configure {data_yaml.name} with correct dataset paths")
        return False

    # Training command
    cmd = [
        "yolo", "train",
        f"model=yolov8n.pt",
        f"data={data_yaml}",
        f"epochs={epochs}",
        f"imgsz={imgsz}",
        f"batch={batch}",
        f"device={device}",
        f"project={project}",
        f"name={name or default_name}",
        "exist_ok=True",
        "patience=20",          # Early stopping
        "save_period=10",       # Save checkpoint every 10 epochs
        "verbose=True",
    ]

    print(f"\n{'='*60}")
    print(f"  Training {task.upper()} model")
    print(f"{'='*60}")
    print(f"Data config:  {data_yaml}")
    print(f"Epochs:       {epochs}")
    print(f"Image size:   {imgsz}")
    print(f"Batch size:   {batch}")
    print(f"Device:       {device}")
    print(f"Output dir:   {project}/{name or default_name}")
    print(f"Command:      {' '.join(cmd)}")
    print()

    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        print(f"\n✅ {task.upper()} training completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ {task.upper()} training failed with exit code {e.returncode}")
        return False
    except FileNotFoundError:
        print("❌ 'yolo' command not found. Install ultralytics: pip install ultralytics")
        return False


def validate_model(task: str, model_path: str = None):
    """Validate a trained model on validation set."""

    repo_root = Path(__file__).resolve().parent.parent
    training_dir = repo_root / "training"

    if task == "lpr":
        data_yaml = training_dir / "lpr_dataset.yaml"
        default_model = repo_root / "models" / "lpr_yolov8.pt"
    elif task == "seatbelt":
        data_yaml = training_dir / "seatbelt_dataset.yaml"
        default_model = repo_root / "models" / "seatbelt_yolov8.pt"
    else:
        raise ValueError(f"Unknown task: {task}")

    model_file = Path(model_path) if model_path else default_model

    if not model_file.exists():
        print(f"❌ Model not found: {model_file}")
        print(f"   Train first or specify --model-path")
        return False

    cmd = [
        "yolo", "val",
        f"model={model_file}",
        f"data={data_yaml}",
        "split=val",
        "verbose=True",
    ]

    print(f"\n{'='*60}")
    print(f"  Validating {task.upper()} model")
    print(f"{'='*60}")
    print(f"Model: {model_file}")
    print(f"Data:  {data_yaml}")

    try:
        subprocess.run(cmd, check=True)
        print(f"\n✅ {task.upper()} validation completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Validation failed: {e}")
        return False


def export_model(task: str, model_path: str = None, format: str = "onnx"):
    """Export trained model to deployment format (ONNX, TensorRT, etc.)."""

    repo_root = Path(__file__).resolve().parent.parent
    default_model = repo_root / "models" / f"{task}_yolov8.pt"
    model_file = Path(model_path) if model_path else default_model

    if not model_file.exists():
        print(f"❌ Model not found: {model_file}")
        return False

    cmd = [
        "yolo", "export",
        f"model={model_file}",
        f"format={format}",
        "opset=12",
        "simplify=True",
    ]

    print(f"\n{'='*60}")
    print(f"  Exporting {task.upper()} model to {format.upper()}")
    print(f"{'='*60}")
    print(f"Model:  {model_file}")

    try:
        subprocess.run(cmd, check=True)
        print(f"\n✅ Export completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Export failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Smart Traffic Enforcement — Custom Model Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train LPR model
  python train_models.py --task lpr --epochs 100 --imgsz 640

  # Train seatbelt model
  python train_models.py --task seatbelt --epochs 100 --imgsz 640

  # Train both
  python train_models.py --task both --epochs 100

  # Validate trained model
  python train_models.py --task lpr --validate

  # Export to ONNX
  python train_models.py --task lpr --export onnx
        """
    )

    parser.add_argument(
        "--task", choices=["lpr", "seatbelt", "both"], required=True,
        help="Which model to train/validate/export"
    )
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Training image size"
    )
    parser.add_argument(
        "--batch", type=int, default=16,
        help="Batch size"
    )
    parser.add_argument(
        "--device", default="0",
        help="Device: '0' for GPU 0, 'cpu' for CPU, '0,1' for multi-GPU"
    )
    parser.add_argument(
        "--project", default="runs/train",
        help="Output project directory"
    )
    parser.add_argument(
        "--name", default=None,
        help="Run name (default: lpr_train or seatbelt_train)"
    )
    parser.add_argument(
        "--validate", action="store_true",
        help="Run validation on trained model instead of training"
    )
    parser.add_argument(
        "--export", choices=["onnx", "torchscript", "openvino", "tensorrt", "coreml"],
        help="Export model to format (after training/validation)"
    )
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Path to model file for validation/export (default: models/{task}_yolov8.pt)"
    )

    args = parser.parse_args()

    tasks = [args.task] if args.task != "both" else ["lpr", "seatbelt"]
    success = True

    for task in tasks:
        if args.validate:
            ok = validate_model(task, args.model_path)
        elif args.export:
            ok = export_model(task, args.model_path, args.export)
        else:
            ok = run_training(
                task, args.epochs, args.imgsz, args.batch,
                args.device, args.project, args.name
            )
        success = success and ok

    if success:
        print("\n✅ All operations completed successfully!")
        sys.exit(0)
    else:
        print("\n❌ Some operations failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()