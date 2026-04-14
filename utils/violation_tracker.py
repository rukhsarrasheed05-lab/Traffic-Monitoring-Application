"""
Violation Tracker — utils/violation_tracker.py
Tracks signal violations and helmet violations.
Logs violating vehicles (with plate number) to an Excel sheet.
"""

import os
import time
import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side


@dataclass
class Violation:
    track_id:     int
    vehicle_type: str
    violation:    str          # "signal" | "helmet"
    plate:        str
    speed:        float
    timestamp:    str
    frame_no:     int


class ViolationTracker:
    """
    Tracks two types of violations:
    1. Signal violation — vehicle crosses the red stop line
    2. Helmet violation — motorcycle rider without helmet
    
    Writes violations to Excel with timestamp + plate number.
    """
    
    def __init__(self,
                 stop_line_y: int,
                 output_dir: str = "outputs",
                 cooldown_frames: int = 60):
        """
        Args:
            stop_line_y     : Y-coordinate of the red stop line in the frame
            output_dir      : directory to save violation Excel files
            cooldown_frames : prevent same vehicle from being logged twice in N frames
        """
        self.stop_line_y      = stop_line_y
        self.output_dir       = Path(output_dir)
        self.cooldown_frames  = cooldown_frames
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # track_id → last frame when violation was logged (cooldown)
        self._logged: dict[int, int]    = {}
        
        # All violations recorded this session
        self.violations: list[Violation] = []
        
        # Excel workbook
        self._wb, self._ws = self._init_excel()
    
    # ─── EXCEL SETUP ──────────────────────────────────────────────────────────
    def _init_excel(self):
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Violations"
        
        # Header styling
        header_fill = PatternFill("solid", fgColor="CC0000")
        header_font = Font(name="Calibri", bold=True, color="FFFFFF", size=12)
        
        headers = ["#", "Timestamp", "Track ID", "Vehicle Type",
                   "Violation Type", "Number Plate", "Speed (km/h)", "Frame No."]
        col_widths = [5, 22, 10, 15, 18, 15, 14, 12]
        
        for col, (h, w) in enumerate(zip(headers, col_widths), 1):
            cell = ws.cell(row=1, column=col, value=h)
            cell.fill = header_font
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center")
            ws.column_dimensions[chr(64 + col)].width = w
        
        ws.row_dimensions[1].height = 20
        return wb, ws
    
    def _save_excel(self):
        fname = self.output_dir / f"violations_{datetime.date.today()}.xlsx"
        self._wb.save(str(fname))
        return str(fname)
    
    def _add_row(self, v: Violation):
        row_idx = len(self.violations) + 1
        row = self._ws.max_row + 1
        
        alt_fill = PatternFill("solid", fgColor="FFE0E0") if row_idx % 2 == 0 else None
        
        values = [row_idx, v.timestamp, v.track_id, v.vehicle_type,
                  v.violation.upper(), v.plate or "UNREAD",
                  f"{v.speed:.1f}", v.frame_no]
        
        for col, val in enumerate(values, 1):
            cell = self._ws.cell(row=row, column=col, value=val)
            cell.alignment = Alignment(horizontal="center")
            if alt_fill:
                cell.fill = alt_fill
        
        self._save_excel()
    
    # ─── VIOLATION DETECTION ──────────────────────────────────────────────────
    def check_signal_violation(self,
                                track_id:     int,
                                cy:           float,
                                vehicle_type: str,
                                plate:        str,
                                speed:        float,
                                frame_no:     int,
                                is_red:       bool = True) -> bool:
        """
        Check if a vehicle has crossed the stop line during a red signal.
        
        Args:
            cy     : centroid Y coordinate of the vehicle
            is_red : True if the traffic signal is currently red
        
        Returns:
            True if this is a new violation
        """
        if not is_red:
            return False
        
        if cy < self.stop_line_y:
            return False
        
        # Cooldown: don't re-log the same vehicle within N frames
        last = self._logged.get(track_id, -9999)
        if frame_no - last < self.cooldown_frames:
            return False
        
        # Log violation
        self._logged[track_id] = frame_no
        v = Violation(
            track_id     = track_id,
            vehicle_type = vehicle_type,
            violation    = "signal",
            plate        = plate,
            speed        = speed,
            timestamp    = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            frame_no     = frame_no,
        )
        self.violations.append(v)
        self._add_row(v)
        return True
    
    def check_helmet_violation(self,
                                track_id:     int,
                                vehicle_type: str,
                                has_helmet:   bool,
                                plate:        str,
                                speed:        float,
                                frame_no:     int) -> bool:
        """
        Log a helmet violation for a motorcycle rider without a helmet.
        """
        if vehicle_type not in ("motorcycle", "heavy_bike"):
            return False
        
        if has_helmet:
            return False
        
        last = self._logged.get((track_id, "helmet"), -9999)
        if frame_no - last < self.cooldown_frames:
            return False
        
        self._logged[(track_id, "helmet")] = frame_no
        v = Violation(
            track_id     = track_id,
            vehicle_type = vehicle_type,
            violation    = "helmet",
            plate        = plate,
            speed        = speed,
            timestamp    = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            frame_no     = frame_no,
        )
        self.violations.append(v)
        self._add_row(v)
        return True
    
    def draw_stop_line(self, frame: np.ndarray, is_red: bool = True):
        """Draw the stop line on the frame."""
        import cv2
        color = (0, 0, 255) if is_red else (0, 255, 0)
        h, w = frame.shape[:2]
        cv2.line(frame, (0, self.stop_line_y), (w, self.stop_line_y), color, 3)
        label = "STOP LINE (RED)" if is_red else "STOP LINE (GREEN)"
        cv2.putText(frame, label, (10, self.stop_line_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    @property
    def total_violations(self) -> int:
        return len(self.violations)
    
    @property
    def signal_violations(self) -> int:
        return sum(1 for v in self.violations if v.violation == "signal")
    
    @property
    def helmet_violations(self) -> int:
        return sum(1 for v in self.violations if v.violation == "helmet")
