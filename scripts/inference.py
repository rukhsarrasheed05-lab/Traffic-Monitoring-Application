"""
Inference Script — scripts/inference.py
Runs the full traffic monitoring pipeline on a video file.

Usage:
    python scripts/inference.py --source video.mp4
    python scripts/inference.py --source video.mp4 --stop-line 400 --signal red
    python scripts/inference.py --source 0  # webcam
"""

import sys
import cv2
import argparse
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from collections import defaultdict

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.speed_estimator    import SpeedEstimator, draw_speed_label
from utils.plate_ocr          import read_plate, crop_plate_from_frame
from utils.violation_tracker  import ViolationTracker

# ─── CLASS DEFINITIONS ───────────────────────────────────────────────────────
CLASS_NAMES = {
    0: "car",
    1: "motorcycle",
    2: "bicycle",
    3: "auto",
    4: "truck",
    5: "tanker",
    6: "heavy_bike",
}

# Color per class (BGR)
CLASS_COLORS = {
    0: (86, 180, 233),    # car        — sky blue
    1: (230, 159, 0),     # motorcycle — amber
    2: (0, 158, 115),     # bicycle    — teal
    3: (240, 228, 66),    # auto       — yellow
    4: (0, 114, 178),     # truck      — blue
    5: (213, 94, 0),      # tanker     — red-orange
    6: (204, 121, 167),   # heavy_bike — pink
}

MOTORCYCLE_CLASSES = {1, 6}  # need helmet check


# ─── ARGS ────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Traffic Monitoring Inference")
    p.add_argument("--source",       type=str,   default="0",
                                     help="Video file path or '0' for webcam")
    p.add_argument("--model",        type=str,   default="models/traffic_v1/weights/best.pt")
    p.add_argument("--conf",         type=float, default=0.4,  help="Detection confidence threshold")
    p.add_argument("--iou",          type=float, default=0.5,  help="NMS IoU threshold")
    p.add_argument("--stop-line",    type=int,   default=None, help="Y-coordinate of stop line")
    p.add_argument("--signal",       type=str,   default="red", choices=["red","green"])
    p.add_argument("--px-per-meter", type=float, default=8.0,  help="Pixels per meter for speed calibration")
    p.add_argument("--output",       type=str,   default="outputs/result.mp4")
    p.add_argument("--show",         action="store_true",      help="Show live preview window")
    p.add_argument("--no-ocr",       action="store_true",      help="Disable number plate OCR (faster)")
    return p.parse_args()


# ─── HELPERS ─────────────────────────────────────────────────────────────────
def draw_info_panel(frame: np.ndarray, stats: dict):
    """Draw statistics panel on top-left of frame."""
    panel_h = 160
    panel_w = 260
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    lines = [
        f"Frame : {stats['frame']:5d}",
        f"Vehicles: {stats['count']:3d}",
        f"Signal violations: {stats['signal_v']}",
        f"Helmet violations: {stats['helmet_v']}",
        f"Signal: {stats['signal'].upper()}",
    ]
    
    for i, line in enumerate(lines):
        y = 24 + i * 26
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)


def draw_bbox(frame, x1, y1, x2, y2, label, color, track_id):
    """Draw bounding box + label on frame."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Label background
    text = f"#{track_id} {label}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, text, (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


# ─── MAIN INFERENCE LOOP ─────────────────────────────────────────────────────
def run(args):
    # Load model
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        print("Train first: python scripts/train.py")
        sys.exit(1)
    
    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path))
    
    # Load also helmet detection model (separate or same model with helmet class)
    # If helmet is a class in your main model, it's already handled.
    # Here we assume class 7 = helmet if retrained, otherwise skip.
    
    # Open video
    source = int(args.source) if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video source: {args.source}")
        sys.exit(1)
    
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Stop line default: 2/3 down the frame
    stop_line_y = args.stop_line or int(height * 0.65)
    
    print(f"Video: {width}x{height} @ {fps:.1f} FPS")
    print(f"Stop line Y: {stop_line_y}")
    
    # Output writer
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (width, height)
    )
    
    # Modules
    speed_estimator = SpeedEstimator(fps=fps, pixels_per_meter=args.px_per_meter)
    violation_tracker = ViolationTracker(
        stop_line_y=stop_line_y,
        output_dir="outputs"
    )
    is_red = (args.signal == "red")
    
    # Tracking state
    track_plates: dict[int, str]   = {}   # track_id → plate text
    track_speeds: dict[int, float] = {}   # track_id → latest speed
    vehicle_count = 0
    counted_ids   = set()
    
    frame_no = 0
    print("\nProcessing video... (press Q to quit if --show)")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_no += 1
        
        # ── Run YOLO with tracking ──
        results = model.track(
            frame,
            conf       = args.conf,
            iou        = args.iou,
            persist    = True,       # keep track IDs between frames
            tracker    = "bytetrack.yaml",  # ByteTrack algorithm
            verbose    = False,
        )
        
        if results[0].boxes is None:
            writer.write(frame)
            continue
        
        boxes = results[0].boxes
        
        for box in boxes:
            # Extract data
            if box.id is None:
                continue
            
            track_id = int(box.id[0])
            cls_id   = int(box.cls[0])
            conf     = float(box.conf[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            
            class_name = CLASS_NAMES.get(cls_id, "unknown")
            color      = CLASS_COLORS.get(cls_id, (255, 255, 255))
            
            # ── Speed estimation ──
            speed = speed_estimator.update(track_id, cx, cy, frame_no) or 0.0
            track_speeds[track_id] = speed
            
            # ── Vehicle counting ──
            if track_id not in counted_ids:
                counted_ids.add(track_id)
                vehicle_count += 1
            
            # ── Number plate OCR (every 15 frames per vehicle) ──
            if not args.no_ocr and frame_no % 15 == 0:
                plate_crop = crop_plate_from_frame(frame, (x1, y1, x2, y2))
                plate_text = read_plate(plate_crop)
                if plate_text:
                    track_plates[track_id] = plate_text
            plate = track_plates.get(track_id, "")
            
            # ── Signal violation detection ──
            is_violation = violation_tracker.check_signal_violation(
                track_id=track_id, cy=cy,
                vehicle_type=class_name, plate=plate,
                speed=speed, frame_no=frame_no, is_red=is_red
            )
            
            # ── Helmet violation (simplified: no helmet model = random demo) ──
            # In production: use a separate YOLO model trained on helmet/no-helmet
            # Here we simulate: if motorcycle and speed > 0, assume no helmet check
            has_helmet = True   # Replace with: helmet_model.predict(frame_crop)
            if cls_id in MOTORCYCLE_CLASSES:
                # Placeholder: log every 300 frames for demo
                violation_tracker.check_helmet_violation(
                    track_id=track_id, vehicle_type=class_name,
                    has_helmet=has_helmet, plate=plate,
                    speed=speed, frame_no=frame_no
                )
            
            # ── Draw ──
            draw_bbox(frame, x1, y1, x2, y2, class_name, color, track_id)
            draw_speed_label(frame, cx, y1 - 30, speed, color)
            
            # Violation flash
            if is_violation:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
                cv2.putText(frame, "VIOLATION!", (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Plate overlay
            if plate:
                cv2.putText(frame, plate, (x1, y2 + 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # ── Draw stop line ──
        violation_tracker.draw_stop_line(frame, is_red)
        
        # ── Info panel ──
        draw_info_panel(frame, {
            "frame":    frame_no,
            "count":    vehicle_count,
            "signal_v": violation_tracker.signal_violations,
            "helmet_v": violation_tracker.helmet_violations,
            "signal":   args.signal,
        })
        
        writer.write(frame)
        
        if args.show:
            cv2.imshow("Traffic Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    
    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print("INFERENCE COMPLETE")
    print(f"  Output video     : {out_path}")
    print(f"  Total frames     : {frame_no}")
    print(f"  Vehicles counted : {vehicle_count}")
    print(f"  Signal violations: {violation_tracker.signal_violations}")
    print(f"  Helmet violations: {violation_tracker.helmet_violations}")
    print(f"  Violation log    : outputs/violations_{__import__('datetime').date.today()}.xlsx")
    print("="*60)


if __name__ == "__main__":
    args = parse_args()
    run(args)
