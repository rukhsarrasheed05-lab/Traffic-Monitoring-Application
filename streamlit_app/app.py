"""
Streamlit App — streamlit_app/app.py
Traffic Monitoring System Front-End Interface

Run: streamlit run streamlit_app/app.py
"""

import sys
import os
import time
import tempfile
import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.speed_estimator   import SpeedEstimator, draw_speed_label
from utils.plate_ocr         import read_plate, crop_plate_from_frame
from utils.violation_tracker import ViolationTracker

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Traffic Monitoring System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── STYLING ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        border-left: 4px solid #e94560;
    }
    .main-header h1 { color: white; margin: 0; font-size: 2rem; }
    .main-header p  { color: #a0a0b0; margin: 0.3rem 0 0; }

    .metric-card {
        background: #1a1a2e;
        border: 1px solid #2a2a4e;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        color: white;
    }
    .metric-card .value { font-size: 2.2rem; font-weight: bold; color: #4ecdc4; }
    .metric-card .label { font-size: 0.8rem; color: #a0a0b0; margin-top: 4px; }

    .violation-badge {
        display: inline-block;
        background: #e94560;
        color: white;
        padding: 0.2rem 0.7rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: bold;
    }
    .stButton > button {
        background: #e94560;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
    .stButton > button:hover { background: #c73652; }
</style>
""", unsafe_allow_html=True)

# ─── HEADER ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🚦 Traffic Monitoring System</h1>
    <p>AI-Powered Vehicle Detection · Speed Estimation · Violation Alerts</p>
</div>
""", unsafe_allow_html=True)

# ─── CLASS CONFIG ─────────────────────────────────────────────────────────────
CLASS_NAMES = {0:"car", 1:"motorcycle", 2:"bicycle", 3:"auto",
               4:"truck", 5:"tanker", 6:"heavy_bike"}
CLASS_COLORS = {
    0:(86,180,233), 1:(230,159,0), 2:(0,158,115),
    3:(240,228,66), 4:(0,114,178), 5:(213,94,0), 6:(204,121,167),
}

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/traffic-light.png", width=60)
    st.title("⚙️ Settings")
    
    st.markdown("### Model")
    model_path = st.text_input("Model path (best.pt)", value="models/traffic_v1/weights/best.pt")
    conf_threshold = st.slider("Confidence threshold", 0.1, 0.9, 0.4, 0.05)
    iou_threshold  = st.slider("IoU (NMS) threshold",  0.1, 0.9, 0.5, 0.05)
    
    st.markdown("### Traffic Signal")
    signal_state = st.selectbox("Signal state", ["Red (violations active)", "Green"])
    is_red = "Red" in signal_state
    
    st.markdown("### Detection")
    stop_line_pct = st.slider("Stop line position (% from top)", 20, 90, 65)
    px_per_meter  = st.slider("Pixels per meter (calibration)", 2.0, 50.0, 8.0, 0.5)
    enable_ocr    = st.checkbox("Enable number plate OCR", value=True)
    ocr_interval  = st.slider("OCR every N frames", 5, 60, 15) if enable_ocr else 15
    
    st.markdown("### Export")
    save_output_video = st.checkbox("Save output video", value=True)
    
    st.markdown("---")
    st.caption("Traffic Monitoring System v1.0\nBuilt with YOLOv8 + Streamlit")

# ─── LOAD MODEL ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(path: str):
    """Load YOLO model (cached)."""
    if not Path(path).exists():
        return None
    return YOLO(path)

model = load_model(model_path)

if model is None:
    st.error(f"⚠️ Model not found at `{model_path}`.")
    st.info("Train the model first:\n```bash\npython scripts/train.py\n```")
    st.stop()

st.success(f"✅ Model loaded: `{model_path}`")

# ─── FILE UPLOAD ──────────────────────────────────────────────────────────────
st.markdown("## 📹 Upload Traffic Video")
uploaded_file = st.file_uploader(
    "Drop a traffic video (MP4, AVI, MOV)",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_file is None:
    st.info("Upload a traffic video to begin detection.")
    
    # Demo mode hint
    with st.expander("📖 How to use"):
        st.markdown("""
        1. **Upload** a traffic video using the uploader above
        2. **Configure** signal state and detection settings in the sidebar
        3. **Click** `Run Detection` to start processing
        4. **View** detections, speed estimates, and violation alerts
        5. **Download** the processed video and violation Excel log
        """)
    st.stop()

# ─── MAIN PROCESSING ─────────────────────────────────────────────────────────
st.markdown("## 🔍 Detection Results")

col1, col2 = st.columns([3, 1])

with col2:
    run_btn = st.button("🚀 Run Detection", use_container_width=True)
    
    st.markdown("### Live Stats")
    frame_counter     = st.metric("Frame",        "—")
    vehicle_counter   = st.metric("Vehicles",     "—")
    signal_viol_count = st.metric("Signal Viol.", "—")
    helmet_viol_count = st.metric("Helmet Viol.", "—")
    
    violation_feed = st.empty()

with col1:
    video_placeholder = st.empty()

# Metrics row
m1, m2, m3, m4 = st.columns(4)

# Violation log section
st.markdown("## 📋 Violation Log")
violation_table = st.empty()
download_col1, download_col2 = st.columns(2)

# ─── PROCESSING LOGIC ────────────────────────────────────────────────────────
if run_btn:
    # Save uploaded video to temp file
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    
    cap    = cv2.VideoCapture(tmp_path)
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    stop_line_y = int(height * stop_line_pct / 100)
    
    # Output writer
    out_tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    writer = cv2.VideoWriter(
        out_tmp.name,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (width, height)
    ) if save_output_video else None
    
    # Modules
    speed_est   = SpeedEstimator(fps=fps, pixels_per_meter=px_per_meter)
    viol_tracker = ViolationTracker(
        stop_line_y=stop_line_y,
        output_dir=tempfile.gettempdir()
    )
    
    track_plates: dict = {}
    track_speeds: dict = {}
    counted_ids   = set()
    frame_no      = 0
    class_counts  = {v: 0 for v in CLASS_NAMES.values()}
    
    progress_bar = st.progress(0)
    status_text  = st.empty()
    
    # ── Frame loop ──
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_no += 1
        progress  = min(frame_no / max(total_frames, 1), 1.0)
        progress_bar.progress(progress)
        status_text.text(f"Processing frame {frame_no}/{total_frames}...")
        
        # YOLO tracking
        results = model.track(
            frame, conf=conf_threshold, iou=iou_threshold,
            persist=True, tracker="bytetrack.yaml", verbose=False
        )
        
        if results[0].boxes is not None:
            for box in results[0].boxes:
                if box.id is None:
                    continue
                
                track_id = int(box.id[0])
                cls_id   = int(box.cls[0])
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                cx, cy = (x1+x2)//2, (y1+y2)//2
                
                class_name = CLASS_NAMES.get(cls_id, "unknown")
                color      = CLASS_COLORS.get(cls_id, (255,255,255))
                
                # Speed
                speed = speed_est.update(track_id, cx, cy, frame_no) or 0.0
                
                # Count
                if track_id not in counted_ids:
                    counted_ids.add(track_id)
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                
                # OCR
                if enable_ocr and frame_no % ocr_interval == 0:
                    crop  = crop_plate_from_frame(frame, (x1,y1,x2,y2))
                    plate = read_plate(crop)
                    if plate:
                        track_plates[track_id] = plate
                plate = track_plates.get(track_id, "")
                
                # Violations
                sig_v = viol_tracker.check_signal_violation(
                    track_id, cy, class_name, plate, speed, frame_no, is_red
                )
                
                # Draw
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                label_text = f"#{track_id} {class_name} {speed:.0f}km/h"
                cv2.putText(frame, label_text, (x1, y1-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                if plate:
                    cv2.putText(frame, plate, (x1, y2+20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)
                if sig_v:
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 4)
                    cv2.putText(frame, "VIOLATION!", (x1, y2+45),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        
        # Stop line
        viol_tracker.draw_stop_line(frame, is_red)
        
        # Info overlay
        info = [
            f"Frame: {frame_no}",
            f"Vehicles: {len(counted_ids)}",
            f"Violations: {viol_tracker.signal_violations}",
        ]
        for i, t in enumerate(info):
            cv2.putText(frame, t, (10, 25+i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        
        if writer:
            writer.write(frame)
        
        # Update Streamlit display every 5 frames
        if frame_no % 5 == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(rgb, channels="RGB", use_container_width=True)
            
            with col2:
                st.metric("Frame",        frame_no,      delta=None)
                st.metric("Vehicles",     len(counted_ids))
                st.metric("Signal Viol.", viol_tracker.signal_violations)
                st.metric("Helmet Viol.", viol_tracker.helmet_violations)
    
    cap.release()
    if writer:
        writer.release()
    
    progress_bar.progress(1.0)
    status_text.success("✅ Processing complete!")
    
    # ── Final stats ──
    st.markdown("### 📊 Final Summary")
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Total Frames",      frame_no)
    mc2.metric("Total Vehicles",    len(counted_ids))
    mc3.metric("Signal Violations", viol_tracker.signal_violations)
    mc4.metric("Helmet Violations", viol_tracker.helmet_violations)
    
    # Class breakdown
    st.markdown("#### Vehicle Type Breakdown")
    st.bar_chart({k: v for k, v in class_counts.items() if v > 0})
    
    # Violation table
    if viol_tracker.violations:
        import pandas as pd
        df = pd.DataFrame([{
            "Time":         v.timestamp,
            "Track ID":     v.track_id,
            "Vehicle":      v.vehicle_type,
            "Violation":    v.violation.upper(),
            "Plate":        v.plate or "UNREAD",
            "Speed (km/h)": f"{v.speed:.1f}",
        } for v in viol_tracker.violations])
        
        violation_table.dataframe(df, use_container_width=True)
        
        # Download violation Excel
        import io
        excel_buf = io.BytesIO()
        df.to_excel(excel_buf, index=False)
        with download_col1:
            st.download_button(
                "📥 Download Violations Excel",
                data=excel_buf.getvalue(),
                file_name=f"violations_{datetime.date.today()}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
    else:
        violation_table.info("No violations detected.")
    
    # Download processed video
    if writer and Path(out_tmp.name).exists():
        with open(out_tmp.name, "rb") as f:
            with download_col2:
                st.download_button(
                    "🎥 Download Processed Video",
                    data=f.read(),
                    file_name="traffic_output.mp4",
                    mime="video/mp4"
                )
    
    # Cleanup
    os.unlink(tmp_path)
