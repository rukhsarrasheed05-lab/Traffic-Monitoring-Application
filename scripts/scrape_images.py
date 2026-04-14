"""
Dataset Collection Script — scrape_images.py
Uses icrawler + requests to collect traffic images for each vehicle class.
Run: python scripts/scrape_images.py
"""

import os
import time
import shutil
from pathlib import Path
from icrawler.builtin import BingImageCrawler, GoogleImageCrawler

# ─── CONFIG ──────────────────────────────────────────────────────────────────
OUTPUT_DIR = Path("dataset/raw_images")
IMAGES_PER_QUERY = 150  # multiple queries per class to reach 500+

CLASSES = {
    "car":        ["car on road Pakistan", "car traffic street", "car front view road", "sedan car traffic"],
    "motorcycle": ["motorcycle road Pakistan", "motorbike street traffic", "bike rider road"],
    "bicycle":    ["bicycle road traffic", "cyclist street", "bicycle rider Pakistan"],
    "rickshaw":   ["auto rickshaw Pakistan", "tuk tuk street", "auto rickshaw traffic"],
    "truck":      ["truck road Pakistan", "heavy truck traffic street", "goods truck road"],
    "tanker":     ["oil tanker truck road", "fuel tanker traffic", "tanker vehicle street"],
    "heavy_bike": ["heavy motorcycle road", "superbike street traffic", "heavy bike Pakistan"],
}

# ─── HELPERS ─────────────────────────────────────────────────────────────────
def crawl_bing(query: str, save_dir: Path, num: int):
    crawler = BingImageCrawler(storage={"root_dir": str(save_dir)})
    crawler.crawl(keyword=query, max_num=num, overwrite=False)

def crawl_google(query: str, save_dir: Path, num: int):
    try:
        crawler = GoogleImageCrawler(storage={"root_dir": str(save_dir)})
        crawler.crawl(keyword=query, max_num=num, overwrite=False)
    except Exception as e:
        print(f"  [Google] Error: {e} — skipping")

def rename_images(folder: Path, class_name: str, start_idx: int = 0):
    """Rename all images to class_name_NNNN.jpg"""
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    imgs = sorted([f for f in folder.iterdir() if f.suffix.lower() in exts])
    for i, img_path in enumerate(imgs):
        new_name = folder / f"{class_name}_{start_idx + i:04d}{img_path.suffix.lower()}"
        img_path.rename(new_name)
    return len(imgs)

# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    summary = {}
    for class_name, queries in CLASSES.items():
        class_dir = OUTPUT_DIR / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*50}")
        print(f"Collecting: {class_name}")
        print(f"{'='*50}")
        
        img_count = 0
        for q_idx, query in enumerate(queries):
            temp_dir = class_dir / f"tmp_{q_idx}"
            temp_dir.mkdir(exist_ok=True)
            
            print(f"  Bing  → '{query}'")
            crawl_bing(query, temp_dir, IMAGES_PER_QUERY)
            time.sleep(2)
            
            print(f"  Google→ '{query}'")
            crawl_google(query, temp_dir, IMAGES_PER_QUERY // 2)
            time.sleep(2)
            
            # Move all images to class_dir
            for f in temp_dir.iterdir():
                if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                    dest = class_dir / f"{class_name}_{img_count:04d}{f.suffix.lower()}"
                    shutil.move(str(f), str(dest))
                    img_count += 1
            shutil.rmtree(temp_dir, ignore_errors=True)
            
            print(f"  Total so far: {img_count} images")
            
            if img_count >= 600:
                print(f"  Reached 600+ images for {class_name}, moving on.")
                break
        
        summary[class_name] = img_count
    
    # Print summary
    print("\n" + "="*50)
    print("DATASET COLLECTION SUMMARY")
    print("="*50)
    total = 0
    for cls, cnt in summary.items():
        status = "✓" if cnt >= 500 else "✗ NEEDS MORE"
        print(f"  {cls:12s}: {cnt:4d} images  {status}")
        total += cnt
    print(f"\n  TOTAL: {total} images")
    print("\nNext step: Upload dataset/ to Roboflow for annotation.")

if __name__ == "__main__":
    main()
