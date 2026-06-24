"""Pinhole camera projection and apparent-scale depth estimation."""

from __future__ import annotations

import math
from typing import Tuple


def focal_length_px(frame_width: int, fov_x_deg: float) -> float:
    """Compute horizontal pinhole focal length f_x in pixels."""
    if frame_width <= 0:
        raise ValueError(f"frame_width must be positive, got {frame_width}")
    if not (0.0 < fov_x_deg < 180.0):
        raise ValueError(f"fov_x_deg must be in (0, 180), got {fov_x_deg}")
    return frame_width / (2.0 * math.tan(math.radians(fov_x_deg) / 2.0))


def estimate_depth_from_width(
    pixel_width: float,
    fx: float,
    ref_width_m: float,
    min_depth_m: float = 0.25,
) -> float:
    """Estimate axial depth z(t) = (f_x * W_ref) / w(t) clamped to min_depth_m."""
    safe_w = max(float(pixel_width), 1.0)
    z = (fx * float(ref_width_m)) / safe_w
    return max(z, min_depth_m)


def pinhole_project_to_3d(
    u: float,
    v: float,
    pixel_width: float,
    frame_width: int,
    frame_height: int,
    fx: float,
    ref_width_m: float,
    min_depth_m: float = 0.25,
) -> Tuple[float, float, float, float, float]:
    """Project image centroid (u, v) and width w(t) to (x, y, z, theta_rad, phi_rad)."""
    z = estimate_depth_from_width(pixel_width, fx, ref_width_m, min_depth_m=min_depth_m)
    dx_px = float(u) - 0.5 * frame_width
    dy_px = 0.5 * frame_height - float(v)
    x = (dx_px / fx) * z
    y = (dy_px / fx) * z
    theta = math.atan2(dx_px, fx)
    phi = math.atan2(dy_px, fx)
    return x, y, z, theta, phi
