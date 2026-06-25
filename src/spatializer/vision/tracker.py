"""OpenCV CSRT/KCF tracker with Lucas-Kanade optical flow fallback and subpixel refinement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class Detection:
    """Per-frame 2D tracked target state in pixel coordinates."""

    frame_idx: int
    u: float
    v: float
    width: float
    height: float
    bbox: Tuple[float, float, float, float]
    method: str


def _create_cv_tracker() -> cv2.Tracker:
    """Create CSRT tracker with KCF fallback across OpenCV 4/5 namespaces."""
    for factory in (
        lambda: cv2.TrackerCSRT_create(),
        lambda: cv2.legacy.TrackerCSRT_create(),
        lambda: cv2.TrackerKCF_create(),
        lambda: cv2.legacy.TrackerKCF_create(),
    ):
        try:
            return factory()
        except AttributeError:
            continue
    raise RuntimeError("No OpenCV CSRT/KCF tracker implementation found.")


def auto_detect_target(frame: np.ndarray, next_frame: Optional[np.ndarray] = None) -> Tuple[float, float, float, float]:
    """Auto-detect the primary high-contrast or moving object bbox (x, y, w, h) in frame 0."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1. High-contrast foreground segmentation (Otsu)
    thresh_val, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_ratio = float(np.count_nonzero(mask)) / float(mask.size)

    if 0.0001 < fg_ratio < 0.25 and thresh_val > 20:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            if area >= 16.0:
                x, y, w, h = cv2.boundingRect(largest)
                return float(x), float(y), float(w), float(h)

    # 2. Motion-based fallback when scene has complex static background
    if next_frame is not None:
        gray_next = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, gray_next)
        _, diff_mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(diff_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= 16.0:
                x, y, w, h = cv2.boundingRect(largest)
                return float(x), float(y), float(w), float(h)

    raise RuntimeError("Could not auto-detect a target in frame 0; specify --bbox x,y,w,h.")
