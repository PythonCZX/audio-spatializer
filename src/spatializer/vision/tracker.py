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


def _refine_subpixel_foreground(
    gray: np.ndarray,
    bbox: Tuple[float, float, float, float],
) -> Optional[Tuple[float, float, float, float]]:
    """Refine centroid and equivalent diameter inside a padded ROI when a crisp foreground exists."""
    bx, by, bw, bh = bbox
    pad = max(6, int(round(0.35 * max(bw, bh))))
    h_img, w_img = gray.shape
    x0 = max(0, int(math.floor(bx)) - pad)
    y0 = max(0, int(math.floor(by)) - pad)
    x1 = min(w_img, int(math.ceil(bx + bw)) + pad)
    y1 = min(h_img, int(math.ceil(by + bh)) + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None

    roi = gray[y0:y1, x0:x1]
    min_val = float(np.min(roi))
    max_val = float(np.max(roi))
    if max_val - min_val < 60.0:
        return None

    # Check if ROI is cleanly bimodal with a uniform background border
    border = np.concatenate([roi[0, :], roi[-1, :], roi[:, 0], roi[:, -1]])
    if float(np.std(border)) > 25.0:
        return None
    bg_med = float(np.median(border))
    if max_val - bg_med < 60.0:
        return None

    norm = np.clip((roi.astype(np.float64) - bg_med) / (max_val - bg_med), 0.0, 1.0)
    # Suppress tiny compression ringing (< 5%) before computing moments
    norm[norm < 0.05] = 0.0
    total_mass = float(np.sum(norm))
    if total_mass < 9.0:
        return None

    # Ensure foreground does not touch ROI borders (otherwise box is clipped)
    if np.max(norm[0, :]) > 0.5 or np.max(norm[-1, :]) > 0.5 or np.max(norm[:, 0]) > 0.5 or np.max(norm[:, -1]) > 0.5:
        return None

    yy, xx = np.ogrid[y0:y1, x0:x1]
    u = float(np.sum(norm * xx) / total_mass)
    v = float(np.sum(norm * yy) / total_mass)

    # For circular/compact targets, area-equivalent diameter preserves subpixel scale accurately
    eq_diam = 2.0 * math.sqrt(total_mass / math.pi)
    # Also check bounding extent of core (>0.5) to avoid skewing elongated shapes
    ys_core, xs_core = np.where(norm >= 0.5)
    if len(xs_core) == 0:
        return None
    extent_w = float(xs_core.max() - xs_core.min() + 1)
    extent_h = float(ys_core.max() - ys_core.min() + 1)
    aspect = max(extent_w, extent_h) / max(1.0, min(extent_w, extent_h))
    width = eq_diam if aspect < 1.35 else extent_w
    height = eq_diam if aspect < 1.35 else extent_h
    return u, v, width, height


class ObjectTracker:
    """CSRT/KCF tracker with Lucas-Kanade optical flow fallback and optional subpixel refinement."""

    def __init__(self, init_bbox: Optional[Tuple[float, float, float, float]] = None) -> None:
        self._init_bbox = init_bbox
        self._tracker: Optional[cv2.Tracker] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_bbox: Optional[Tuple[float, float, float, float]] = None
        self._frame_idx = 0

    def _init_cv_tracker(self, frame: np.ndarray, bbox: Tuple[float, float, float, float]) -> None:
        x, y, w, h = bbox
        int_bbox = (
            max(0, int(round(x))),
            max(0, int(round(y))),
            max(4, int(round(w))),
            max(4, int(round(h))),
        )
        self._tracker = _create_cv_tracker()
        self._tracker.init(frame, int_bbox)

    def _lk_fallback(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        prev_bbox: Tuple[float, float, float, float],
    ) -> Optional[Tuple[float, float, float, float]]:
        bx, by, bw, bh = prev_bbox
        h_img, w_img = prev_gray.shape
        x0 = max(0, int(math.floor(bx)))
        y0 = max(0, int(math.floor(by)))
        x1 = min(w_img, int(math.ceil(bx + bw)))
        y1 = min(h_img, int(math.ceil(by + bh)))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None

        mask = np.zeros_like(prev_gray)
        mask[y0:y1, x0:x1] = 255
        pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=40, qualityLevel=0.01, minDistance=3, mask=mask)
        if pts is None or len(pts) < 3:
            return None

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None)
        if next_pts is None or status is None:
            return None

        good_mask = status.ravel() == 1
        good_old = pts[good_mask].reshape(-1, 2)
        good_new = next_pts[good_mask].reshape(-1, 2)
        if len(good_old) < 3:
            return None

        delta = good_new - good_old
        dx = float(np.median(delta[:, 0]))
        dy = float(np.median(delta[:, 1]))
        new_x = float(np.clip(bx + dx, 0.0, max(0.0, w_img - bw)))
        new_y = float(np.clip(by + dy, 0.0, max(0.0, h_img - bh)))
        return new_x, new_y, bw, bh

    def update(self, frame: np.ndarray, next_frame: Optional[np.ndarray] = None) -> Detection:
        """Process the next BGR video frame and return the tracked Detection."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self._tracker is None:
            bbox = self._init_bbox if self._init_bbox is not None else auto_detect_target(frame, next_frame)
            refined = _refine_subpixel_foreground(gray, bbox)
            if refined is not None:
                u, v, w, h = refined
                init_box = (u - 0.5 * w, v - 0.5 * h, w, h)
                method = "init+subpixel"
            else:
                u = bbox[0] + 0.5 * bbox[2]
                v = bbox[1] + 0.5 * bbox[3]
                w, h = bbox[2], bbox[3]
                init_box = bbox
                method = "init"
            self._init_cv_tracker(frame, init_box)
            self._prev_gray = gray
            self._prev_bbox = init_box
            det = Detection(self._frame_idx, u, v, w, h, init_box, method)
            self._frame_idx += 1
            return det

        ok, raw_bbox = self._tracker.update(frame)
        method = "csrt"
        if ok and raw_bbox[2] >= 2 and raw_bbox[3] >= 2:
            bbox = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
        else:
            assert self._prev_gray is not None and self._prev_bbox is not None
            lk_bbox = self._lk_fallback(self._prev_gray, gray, self._prev_bbox)
            if lk_bbox is not None:
                bbox = lk_bbox
                method = "lk_fallback"
                self._init_cv_tracker(frame, bbox)
            else:
                bbox = self._prev_bbox
                method = "hold"

        refined = _refine_subpixel_foreground(gray, bbox)
        if refined is not None:
            u, v, w, h = refined
            bbox = (u - 0.5 * w, v - 0.5 * h, w, h)
            method = f"{method}+subpixel"
        else:
            u = bbox[0] + 0.5 * bbox[2]
            v = bbox[1] + 0.5 * bbox[3]
            w, h = bbox[2], bbox[3]

        self._prev_gray = gray
        self._prev_bbox = bbox
        det = Detection(self._frame_idx, u, v, w, h, bbox, method)
        self._frame_idx += 1
        return det
