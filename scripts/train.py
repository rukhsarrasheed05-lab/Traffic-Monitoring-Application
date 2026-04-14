"""
Model Training Script — train.py
Trains YOLOv8 on the traffic dataset for 300 epochs.
Run locally or on Google Colab / Kaggle with GPU.

Usage:
    python scripts/train.py
    python scripts/train.py --epochs 100 --batch 8   # for testing
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

# ─── CONFIG ───────────────────────────────────────────────────────────────────
DATA_YAML   = "dataset/data.yaml"
MODEL_BASE  = "yolov8m.pt"         # medium model: good balance speed/accuracy
                                    # options: yolov8n.pt (nano), yolov8s.pt, yolov8l.pt
EPOCHS      = 300
BATCH_SIZE  = 16                    # reduce to 8 if GPU OOM
IMG_SIZE    = 640
PATIENCE    = 50                    # early stopping patience
PROJECT     = "models"
RUN_NAME    = "traffic_v1"

# ─── ARGUMENT PARSER ──────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Traffic Monitor")
    parser.add_argument("--epochs",  type=int, default=EPOCHS,     help="Number of training epochs")
    parser.add_argument("--batch",   type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--imgsz",   type=int, default=IMG_SIZE,   help="Image size")
    parser.add_argument("--data",    type=str, default=DATA_YAML,  help="Path to data.yaml")
    parser.add_argument("--model",   type=str, default=MODEL_BASE, help="Base YOLO model")
    parser.add_argument("--resume",  action="store_true",          help="Resume from last checkpoint")
    return parser.parse_args()

# ─── TRAINING ────────────────────────────────────────────────────────────────
def train(args):
    print("="*60)
    print("TRAFFIC MONITORING — YOLOv8 TRAINING")
    print("="*60)
    print(f"  Model    : {args.model}")
    print(f"  Data     : {args.data}")
    print(f"  Epochs   : {args.epochs}")
    print(f"  Batch    : {args.batch}")
    print(f"  Img size : {args.imgsz}")
    print("="*60)
    
    # Load model
    if args.resume:
        # Resume from last checkpoint
        last_ckpt = Path(PROJECT) / RUN_NAME / "weights" / "last.pt"
        if last_ckpt.exists():
            model = YOLO(str(last_ckpt))
            print(f"Resuming from: {last_ckpt}")
        else:
            print("No checkpoint found, starting fresh.")
            model = YOLO(args.model)
    else:
        model = YOLO(args.model)
    
    # Training configuration
    results = model.train(
        data      = args.data,
        epochs    = args.epochs,
        batch     = args.batch,
        imgsz     = args.imgsz,
        patience  = PATIENCE,         # early stopping
        project   = PROJECT,
        name      = RUN_NAME,
        
        # Augmentation (required by assignment)
        hsv_h     = 0.015,            # hue augmentation
        hsv_s     = 0.7,              # saturation augmentation
        hsv_v     = 0.4,              # value/brightness augmentation
        degrees   = 10.0,             # rotation ±10°
        translate = 0.1,              # translation
        scale     = 0.5,              # scale ±50%
        shear     = 2.0,              # shear
        flipud    = 0.0,              # no vertical flip (cars don't flip)
        fliplr    = 0.5,              # horizontal flip
        mosaic    = 1.0,              # mosaic augmentation
        mixup     = 0.1,              # mixup augmentation
        
        # Optimizer
        optimizer = "AdamW",
        lr0       = 0.001,
        lrf       = 0.01,
        momentum  = 0.937,
        weight_decay = 0.0005,
        warmup_epochs = 3,
        
        # Logging
        plots     = True,             # save training plots
        save      = True,
        save_period = 50,             # save checkpoint every 50 epochs
        workers   = 4,
        
        # Device
        device    = 0,                # GPU 0; use 'cpu' if no GPU
        amp       = True,             # mixed precision training
        verbose   = True,
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print(f"Best model saved at: {PROJECT}/{RUN_NAME}/weights/best.pt")
    print("="*60)
    
    # Validate on test set
    print("\nRunning validation on test set...")
    best_model = YOLO(f"{PROJECT}/{RUN_NAME}/weights/best.pt")
    val_results = best_model.val(data=args.data, split="test", imgsz=args.imgsz)
    
    print(f"\nTest Results:")
    print(f"  mAP50     : {val_results.box.map50:.4f}")
    print(f"  mAP50-95  : {val_results.box.map:.4f}")
    print(f"  Precision : {val_results.box.mp:.4f}")
    print(f"  Recall    : {val_results.box.mr:.4f}")
    
    return results

# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    
    # Verify data.yaml exists
    if not Path(args.data).exists():
        print(f"ERROR: {args.data} not found!")
        print("Please download dataset from Roboflow and place data.yaml in dataset/")
        exit(1)
    
    train(args)
