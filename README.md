# Traffic Monitoring Application
### AI & Data Science Assignment — Rukhsar

## Project Overview
An AI-based Traffic Monitoring System using YOLOv8 for:
- Vehicle detection & classification (7 classes)
- Speed estimation (km/h)
- Vehicle counting
- Signal violation detection
- Helmet detection
- Number plate OCR → Excel logging

---

## Project Structure
```
traffic_monitoring/
├── dataset/                  # Dataset images & annotations
├── models/                   # best.pt trained model
├── scripts/
│   ├── scrape_images.py      # Web scraping for dataset
│   ├── train.py              # YOLOv8 training script
│   └── inference.py          # Full inference pipeline
├── streamlit_app/
│   └── app.py                # Streamlit UI
├── notebooks/
│   └── training_colab.ipynb  # Google Colab training notebook
├── utils/
│   ├── speed_estimator.py    # Speed detection module
│   ├── plate_ocr.py          # Number plate OCR module
│   └── violation_tracker.py  # Violation + Excel logger
├── outputs/                  # Output videos & violation logs
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/traffic-monitoring.git
cd traffic_monitoring
pip install -r requirements.txt
```

### 2. Dataset (Roboflow)
- Upload images to [Roboflow](https://roboflow.com)
- Annotate with bounding boxes
- Export in YOLOv8 format
- Download `data.yaml` into `dataset/`

### 3. Train Model
```bash
python scripts/train.py
```
Or open `notebooks/training_colab.ipynb` in Google Colab (T4 GPU)

### 4. Run Inference
```bash
python scripts/inference.py --source path/to/video.mp4
```

### 5. Launch Streamlit App
```bash
streamlit run streamlit_app/app.py
```

---

## Classes
| ID | Class |
|----|-------|
| 0 | Car |
| 1 | Motorcycle |
| 2 | Bicycle |
| 3 | Auto/Rickshaw |
| 4 | Truck |
| 5 | Tanker |
| 6 | Heavy Bike |

---

## Tech Stack
- **Model**: YOLOv8 (Ultralytics)
- **OCR**: EasyOCR / PaddleOCR
- **CV**: OpenCV
- **UI**: Streamlit
- **Data**: openpyxl, pandas
- **Scraping**: requests, BeautifulSoup, icrawler

- DEPLOY LINK
- https://rukhsarrasheed05-lab-traffic-monitoring-application-app-tzaqhs.streamlit.app/

SELECT MODEL PATH
yolov8m.pt
