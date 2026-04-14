# Roboflow Dataset Setup Guide
## For: Traffic Monitoring Application Assignment

---

## Step 1: Create Roboflow Account
1. Go to [roboflow.com](https://roboflow.com) and sign up (free)
2. Create a new **Workspace**
3. Create a new **Project** → choose "Object Detection"
4. Name it: `traffic-monitoring-system`

---

## Step 2: Define Classes
Add these 7 classes EXACTLY as written:
```
car
motorcycle
bicycle
auto
truck
tanker
heavy_bike
```

---

## Step 3: Upload Images
1. Run the scraper first: `python scripts/scrape_images.py`
2. This creates `dataset/raw_images/` with 500+ images per class
3. In Roboflow → Upload → drag the folders in
4. Make sure 500+ images per class

---

## Step 4: Annotate (Bounding Boxes)
1. Go to **Annotate** tab in Roboflow
2. Use **Rectangle** tool for all labels
3. Draw tight boxes around each vehicle
4. Label each box with the correct class
5. Use **Auto-Label** (Smart Polygon) to speed up annotation

**Annotation Tips:**
- One box per vehicle visible in frame
- Include partial vehicles at edges
- If a vehicle appears small (< 20px), skip it
- For autos: include the full rickshaw body

---

## Step 5: Preprocessing & Augmentation
In Roboflow → **Generate** → Add preprocessing:
- ✅ Auto-Orient
- ✅ Resize: 640×640 (Stretch)
- ✅ Grayscale (optional)

Add augmentation:
- ✅ Flip: Horizontal
- ✅ Rotation: ±15°
- ✅ Brightness: ±20%
- ✅ Blur: up to 1.5px
- ✅ Noise: up to 2%
- ✅ Cutout: 10% of image

---

## Step 6: Generate and Export
1. Click **Generate Version**
2. After generation: **Export Dataset**
3. Choose format: **YOLOv8**
4. Download ZIP → extract into `dataset/` folder
5. Copy your **API Key** from Roboflow Settings

Your dataset folder should look like:
```
dataset/
  images/
    train/   (*.jpg files)
    valid/   (*.jpg files)
    test/    (*.jpg files)
  labels/
    train/   (*.txt files)
    valid/   (*.txt files)
    test/    (*.txt files)
  data.yaml
```

---

## Step 7: Update data.yaml
Open `dataset/data.yaml` and verify:
```yaml
path: ../dataset
train: images/train
val:   images/valid
test:  images/test
nc: 7
names:
  0: car
  1: motorcycle
  2: bicycle
  3: auto
  4: truck
  5: tanker
  6: heavy_bike
```

---

## Dataset Requirements Check
| Class       | Required | Status |
|-------------|----------|--------|
| car         | 500+     | ☐      |
| motorcycle  | 500+     | ☐      |
| bicycle     | 500+     | ☐      |
| auto        | 500+     | ☐      |
| truck       | 500+     | ☐      |
| tanker      | 500+     | ☐      |
| heavy_bike  | 500+     | ☐      |

**Tips to reach 500 images:**
- Use multiple search queries in `scrape_images.py`
- Search in different languages (Urdu, Hindi)
- Use Google Images, Bing, Flickr
- Download from Kaggle traffic datasets:
  - `pkumarguptapc/vehicle-detection-dataset`
  - `sshikamaru/car-object-detection`
- Use OpenImages downloader for vehicle classes
