"""Deterministic synthetic video + audio fixture generator (frozen QA harness).

Generates a 4-second, 60 fps MP4 of a white circle moving linearly in 3D pinhole space
paired with a 48 kHz float32 mono WAV (1000 Hz sine or seeded broadband noise).

Geometric note: a pass-by from x = -15 m to +15 m at z = 5 m spans azimuths
[-71.565 deg, +71.565 deg] (143.13 deg total), so DEFAULT_FOV_X_DEG = 150.0 keeps
the target strictly inside the pinhole image frame across the entire pass-by.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.io import wavfile

WIDTH = 1280
HEIGHT = 720
FPS = 60
SAMPLE_RATE = 48000
DEFAULT_FOV_X_DEG = 150.0
W_REF = 1.0
C_SOUND = 343.0
HEAD_RADIUS_M = 0.0875


def find_ffmpeg() -> str:
    """Locate ffmpeg binary, preferring the active Python venv bin directory."""
    for candidate_dir in (Path(sys.prefix) / "bin", Path(sys.executable).parent):
        candidate = candidate_dir / "ffmpeg"
        if candidate.exists():
            return str(candidate)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError("ffmpeg executable not found in venv or PATH")


def compute_focal_length_px(width: int, fov_x_deg: float) -> float:
    """Pinhole horizontal focal length f_x in pixels."""
    return width / (2.0 * math.tan(math.radians(fov_x_deg) / 2.0))


def _draw_subpixel_circle(
    frame: np.ndarray,
    u: float,
    v: float,
    diameter_px: float,
) -> None:
    """Draw a white anti-aliased circle at subpixel center (u, v) in-place."""
    radius = 0.5 * diameter_px
    x0 = max(0, int(math.floor(u - radius - 2.0)))
    x1 = min(frame.shape[1], int(math.ceil(u + radius + 2.0)) + 1)
    y0 = max(0, int(math.floor(v - radius - 2.0)))
    y1 = min(frame.shape[0], int(math.ceil(v + radius + 2.0)) + 1)
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.hypot(xx.astype(np.float64) - u, yy.astype(np.float64) - v)
    coverage = np.clip(radius + 0.5 - dist, 0.0, 1.0)
    val = np.rint(coverage * 255.0).astype(np.uint8)
    frame[y0:y1, x0:x1, :] = val[..., None]


def render_video_stream(
    video_path: Path,
    positions_xyz: np.ndarray,
    fps: int = FPS,
    width: int = WIDTH,
    height: int = HEIGHT,
    fov_x_deg: float = DEFAULT_FOV_X_DEG,
    w_ref: float = W_REF,
) -> None:
    """Stream raw BGR24 frames via subprocess.Popen pipe into FFmpeg (zero temp files)."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fx = compute_focal_length_px(width, fov_x_deg)
    ffmpeg_bin = find_ffmpeg()

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-threads",
        "1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        str(video_path),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        for x, y, z in positions_xyz:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            u = 0.5 * width + fx * (float(x) / float(z))
            v = 0.5 * height - fx * (float(y) / float(z))
            w_px = fx * w_ref / float(z)
            _draw_subpixel_circle(frame, u, v, w_px)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg fixture render failed (code {ret}): {stderr}")
    except Exception:
        proc.kill()
        proc.wait()
        raise
