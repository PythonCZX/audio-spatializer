"""OpenCV diagnostic radar, tracking reticle, and acoustic telemetry HUD renderer."""

from __future__ import annotations

import math
from typing import Tuple

import cv2
import numpy as np

from spatializer.vision.kinematics import TrajectorySample


def render_hud_frame(
    frame: np.ndarray,
    sample: TrajectorySample,
    bbox: Tuple[float, float, float, float],
    fov_x_deg: float,
    speed_of_sound: float = 343.0,
) -> np.ndarray:
    """Draw target reticle, acoustic telemetry box, and polar radar onto a BGR frame."""
    out = frame.copy()
    h, w = out.shape[:2]

    # 1. Target bounding box and center reticle
    bx, by, bw, bh = bbox
    x0, y0 = int(round(bx)), int(round(by))
    x1, y1 = int(round(bx + bw)), int(round(by + bh))
    cx, cy = int(round(bx + 0.5 * bw)), int(round(by + 0.5 * bh))
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 230, 120), 2)
    cv2.drawMarker(out, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)

    # 2. Telemetry panel (top-left)
    panel_w, panel_h = 310, 130
    overlay = out.copy()
    cv2.rectangle(overlay, (16, 16), (16 + panel_w, 16 + panel_h), (15, 20, 28), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
    cv2.rectangle(out, (16, 16), (16 + panel_w, 16 + panel_h), (60, 180, 140), 1)

    doppler_ratio = speed_of_sound / max(speed_of_sound + sample.v_r, 1.0)
    lines = [
        f"t={sample.t:5.2f}s   AZ={math.degrees(sample.theta):+6.1f} deg",
        f"EL={math.degrees(sample.phi):+5.1f} deg   z={sample.z:5.2f} m",
        f"DIST r={sample.r:5.2f} m   v_r={sample.v_r:+6.2f} m/s",
        f"DOPPLER RATIO: {doppler_ratio:.5f}x",
    ]
    for i, text in enumerate(lines):
        cv2.putText(
            out,
            text,
            (28, 44 + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (225, 245, 240),
            1,
            cv2.LINE_AA,
        )

    # 3. Polar top-down radar (top-right)
    radar_r = 68
    rx = w - radar_r - 24
    ry = radar_r + 22
    cv2.circle(out, (rx, ry), radar_r, (20, 30, 38), -1)
    cv2.circle(out, (rx, ry), radar_r, (70, 170, 130), 1)
    cv2.circle(out, (rx, ry), radar_r // 2, (45, 90, 75), 1)

    # Draw camera FOV cone pointing upward (-y on screen)
    half_fov = math.radians(fov_x_deg) / 2.0
    for sign in (-1.0, 1.0):
        ang = sign * half_fov
        px = int(round(rx + radar_r * math.sin(ang)))
        py = int(round(ry - radar_r * math.cos(ang)))
        cv2.line(out, (rx, ry), (px, py), (70, 120, 110), 1, cv2.LINE_AA)

    # Blip mapped up to max_range = 20 m
    norm_r = min(sample.r / 20.0, 0.95)
    bx_rad = int(round(rx + norm_r * radar_r * math.sin(sample.theta)))
    by_rad = int(round(ry - norm_r * radar_r * math.cos(sample.theta)))
    cv2.circle(out, (bx_rad, by_rad), 5, (0, 220, 255), -1, cv2.LINE_AA)
    cv2.circle(out, (rx, ry), 3, (255, 255, 255), -1)

    return out
