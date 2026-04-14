"""
Number Plate OCR — utils/plate_ocr.py
Detects and reads number plates using EasyOCR.
"""

import re
import cv2
import numpy as np
import easyocr

# Lazy-load reader (first call is slow ~3s)
_reader = None

def get_reader():
    global _reader
    if _reader is None:
        # English + Urdu script support
        _reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    return _reader


def preprocess_plate(plate_img: np.ndarray) -> np.ndarray:
    """
    Preprocess a cropped plate image for better OCR accuracy.
    """
    # Resize to standard height
    h, w = plate_img.shape[:2]
    target_h = 80
    scale = target_h / h
    plate_img = cv2.resize(plate_img, (int(w * scale), target_h))
    
    # Convert to grayscale
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    
    # Increase contrast with CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    # Bilateral filter (edge-preserving denoise)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    
    # Otsu thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return thresh


def clean_plate_text(text: str) -> str:
    """
    Clean OCR output to extract valid plate characters.
    Pakistani plates: ABC-1234 or AB-1234 format
    """
    # Remove special characters except hyphens
    text = re.sub(r"[^A-Z0-9\-]", "", text.upper())
    
    # Remove overly short results (noise)
    if len(text) < 3:
        return ""
    
    return text


def read_plate(plate_img: np.ndarray) -> str:
    """
    Read text from a cropped plate image.
    
    Args:
        plate_img: BGR image of the number plate
    
    Returns:
        Plate text string, or empty string if unreadable
    """
    if plate_img is None or plate_img.size == 0:
        return ""
    
    try:
        proc = preprocess_plate(plate_img)
        reader = get_reader()
        
        results = reader.readtext(proc, detail=0, paragraph=False)
        
        if not results:
            return ""
        
        # Join all detected text segments
        raw = " ".join(results)
        cleaned = clean_plate_text(raw)
        
        return cleaned
    
    except Exception as e:
        return ""


def crop_plate_from_frame(frame: np.ndarray, bbox) -> np.ndarray:
    """
    Crop the plate region from a full frame given bounding box.
    
    Args:
        frame : full BGR frame
        bbox  : (x1, y1, x2, y2) integers
    
    Returns:
        Cropped plate image
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    
    # Add small padding
    pad = 5
    h, w = frame.shape[:2]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    
    return frame[y1:y2, x1:x2]
