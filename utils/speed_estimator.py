"""
Speed Estimator — utils/speed_estimator.py
Estimates vehicle speed in km/h using optical flow between frames.
Uses a calibrated pixels-per-meter ratio.
"""

import cv2
import numpy as np
from collections import defaultdict

class SpeedEstimator:
    """
    Estimates speed of tracked vehicles using centroid displacement.
    
    Calibration:
        pixels_per_meter: determined by placing a reference object
                          of known size in the frame.
    """
    
    def __init__(self, fps: float = 30.0, pixels_per_meter: float = 8.0):
        """
        Args:
            fps              : video frame rate
            pixels_per_meter : camera calibration constant (pixels = 1 meter)
                               Typical values:
                                 - 640×480 overhead cam  → ~8-12 px/m
                                 - 1280×720 side-view    → ~20-30 px/m
                               Measure using a known-length object (e.g. 4m car)
        """
        self.fps              = fps
        self.pixels_per_meter = pixels_per_meter
        
        # track_id → list of (frame_no, cx, cy)
        self._history: dict[int, list] = defaultdict(list)
        self._speeds:  dict[int, float] = {}
        
        # Smoothing window (frames)
        self.window = max(5, int(fps // 6))  # ~0.17s window
    
    def update(self, track_id: int, cx: float, cy: float, frame_no: int):
        """
        Update tracker with new centroid position.
        Returns estimated speed in km/h (or None if not enough data).
        """
        self._history[track_id].append((frame_no, cx, cy))
        
        # Keep only recent window
        if len(self._history[track_id]) > self.window * 2:
            self._history[track_id] = self._history[track_id][-self.window * 2:]
        
        return self._compute_speed(track_id)
    
    def _compute_speed(self, track_id: int) -> float | None:
        history = self._history[track_id]
        if len(history) < self.window:
            return None
        
        # Use oldest and newest point in the window
        old = history[-self.window]
        new = history[-1]
        
        frames_elapsed = new[0] - old[0]
        if frames_elapsed == 0:
            return 0.0
        
        # Euclidean pixel displacement
        dx = new[1] - old[1]
        dy = new[2] - old[2]
        pixel_dist = np.sqrt(dx**2 + dy**2)
        
        # Convert to real-world distance
        meters = pixel_dist / self.pixels_per_meter
        
        # Time elapsed in seconds
        seconds = frames_elapsed / self.fps
        
        # Speed in km/h
        speed_kmh = (meters / seconds) * 3.6
        
        # Clamp to realistic range (0–200 km/h)
        speed_kmh = float(np.clip(speed_kmh, 0, 200))
        
        self._speeds[track_id] = speed_kmh
        return speed_kmh
    
    def get_speed(self, track_id: int) -> float:
        """Returns last known speed for a track ID (0 if unknown)."""
        return self._speeds.get(track_id, 0.0)
    
    def reset(self, track_id: int):
        """Remove a track from memory when it leaves the frame."""
        self._history.pop(track_id, None)
        self._speeds.pop(track_id, None)


def draw_speed_label(frame: np.ndarray, cx: int, cy: int,
                     speed: float | None, color=(0, 255, 0)):
    """Draws speed label above a bounding box centroid."""
    if speed is None:
        return
    label = f"{speed:.0f} km/h"
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    x = max(cx - w // 2, 0)
    y = max(cy - 8, h + 4)
    cv2.rectangle(frame, (x - 2, y - h - 2), (x + w + 2, y + 2), (0, 0, 0), -1)
    cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
