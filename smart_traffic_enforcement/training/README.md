# Training Custom Models for Smart Traffic Enforcement

This directory contains configuration and scripts for training custom YOLO models for:
- **License Plate Detection** (`lpr_yolov8.pt`)
- **Seatbelt Classification** (`seatbelt_yolov8.pt`)

## Quick Start

### 1. Prepare Your Dataset

#### For LPR (License Plate Detection)
```
datasets/
└── lpr/
    ├── train/
    │   ├── images/    # Vehicle images with visible plates
    │   └── labels/    # YOLO format: class_id x_center y_center width height
    ├── val/
    │   ├── images/
    │   └── labels/
    └── test/ (optional)
        ├── images/
        └── labels/
```

**Label format** (single class: `plate` = class 0):
```
0 0.52 0.61 0.18 0.08
```
Normalized coordinates: `x_center y_center width height` relative to image dimensions.

#### For Seatbelt (Classification)
```
datasets/
└── seatbelt/
    ├── train/
    │   ├── images/    # Windshield crops
    │   └── labels/    # YOLO format: class_id x_center y_center width height
    ├── val/
    │   ├── images/
    │   └── labels/
    └── test/ (optional)
        ├── images/
        └── labels/
```

**Label format** (two classes: `worn`=0, `not_worn`=1):
```
0 0.50 0.30 0.40 0.35   # Seatbelt worn
1 0.48 0.32 0.38 0.33   # Seatbelt not worn
```

Alternatively, for **classification task** (recommended for seatbelt):
```
datasets/
└── seatbelt/
    ├── train/
    │   ├── worn/
    │   └── not_worn/
    └── val/
        ├── worn/
        └── not_worn/
```
Then use `task: classify` in dataset YAML.

### 2. Configure Dataset Paths

Edit the YAML files in this directory:
- `lpr_dataset.yaml` — Update `path:` to your LPR dataset root
- `seatbelt_dataset.yaml` — Update `path:` to your seatbelt dataset root

### 3. Train Models

```bash
# Train LPR model
python train_models.py --task lpr --epochs 100 --imgsz 640 --batch 16

# Train Seatbelt model
python train_models.py --task seatbelt --epochs 100 --imgsz 640 --batch 16

# Train both
python train_models.py --task both --epochs 100
```

Options:
- `--device 0` — GPU 0 (default), use `cpu` for CPU-only
- `--project runs/train` — Output directory
- `--name my_run` — Custom run name

### 4. Validate Trained Models

```bash
# Validate LPR
python train_models.py --task lpr --validate

# Validate Seatbelt
python train_models.py --task seatbelt --validate
```

### 5. Export for Deployment (Optional)

```bash
# Export to ONNX for faster inference
python train_models.py --task lpr --export onnx
python train_models.py --task seatbelt --export onnx
```

### 6. Copy Weights to Models Directory

After training, copy the best weights:
```bash
cp runs/train/lpr_train/weights/best.pt models/lpr_yolov8.pt
cp runs/train/seatbelt_train/weights/best.pt models/seatbelt_yolov8.pt
```

Or the training script will log the exact path to `best.pt`.

### 7. Verify Models Work

```bash
# Test LPR on sample vehicle crop
python verify_models.py --lpr-image samples/vehicle_crop.jpg

# Test seatbelt on windshield crop
python verify_models.py --seatbelt-image samples/windshield_crop.jpg

# Test full pipeline on video
python verify_models.py --video samples/traffic.mp4 --frames 20
```

## Data Sources

### License Plate Datasets
- **UFPR-ALPR**: https://web.inf.ufpr.br/vri/databases/ufpr-alpr/ (Brazilian plates, ~4500 images)
- **OpenALPR**: https://github.com/openalpr/openalpr (Various countries)
- **Roboflow License Plate**: https://universe.roboflow.com/search?q=license+plate
- **CCPD**: Chinese City Parking Dataset (Chinese plates)
- **AOLP**: Taiwan license plates

### Seatbelt Datasets
- **Roboflow Seatbelt**: https://universe.roboflow.com/search?q=seatbelt
- **Custom collection**: Capture windshield crops from your camera angle

## Training Tips

### LPR Model
- Use `imgsz=640` or `1280` for better small-plate detection
- Augment with `mosaic=1.0`, `mixup=0.1` for robustness
- Train for 100-200 epochs; monitor mAP@0.5
- Expected mAP@0.5: >0.85 on validation

### Seatbelt Model
- Classification task often works better than detection for this
- Use windshield crops (not full vehicle) as input
- Balance classes: equal worn/not_worn samples
- Expected accuracy: >0.85 on validation

### Regional Plate Adaptation
For non-Latin plates (Arabic, Chinese, Devanagari, etc.):
1. Add language to EasyOCR: `Reader(["en", "ar"], gpu=False)`
2. Update `LPRProcessor.set_ocr_languages(["en", "ar"])`
3. Or fine-tune EasyOCR (advanced)

## Model Architecture Notes

- **Base**: YOLOv8n (nano) — fast, ~3.2M params, ~8.7 GFLOPs
- **Input**: 640×640 (default), can use 1280 for small objects
- **Output**: Single class (plate) or two classes (worn/not_worn)
- **Fallback**: If custom model missing, system uses `yolov8n.pt` (degraded performance)

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Low mAP | More data, higher imgsz, longer training |
| Overfitting | More augmentations, dropout, early stopping |
| Slow training | Reduce batch size, use GPU, smaller imgsz |
| OCR fails | Check plate crop quality, adjust `OCR_MIN_CONF` |
| Seatbelt always "Unknown" | Verify windshield crop, check class mapping |

## Integration

Once models are in `models/`:
1. Restart the Streamlit app
2. Check logs for "Custom LPR model loaded successfully"
3. Verify `LPRProcessor.is_custom_model()` returns `True`
4. Run verification script on your camera feed