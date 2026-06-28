"""Zero-temp-file FFmpeg subprocess pipe streaming, probing, and two-pass loudnorm."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Optional

import numpy as np


@dataclass
class VideoMetadata:
    """Probed video stream parameters."""

    width: int
    height: int
    fps: float
    nb_frames: Optional[int]


def find_binary(name: str) -> str:
    """Locate ffmpeg/ffprobe in the active Python environment or system PATH."""
    for candidate_dir in (Path(sys.prefix) / "bin", Path(sys.executable).parent):
        candidate = candidate_dir / name
        if candidate.exists():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required executable '{name}' not found in venv or PATH")


def probe_video(video_path: Path) -> VideoMetadata:
    """Probe video stream width, height, frame rate, and frame count."""
    ffprobe = find_binary("ffprobe")
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {video_path}")
    s = streams[0]
    width = int(s["width"])
    height = int(s["height"])
    rate_str = s.get("avg_frame_rate") or s.get("r_frame_rate") or "30/1"
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        fps = float(num) / max(float(den), 1.0)
    else:
        fps = float(rate_str)
    if fps <= 0.0:
        fps = 30.0
    nb_raw = s.get("nb_frames")
    nb_frames = int(nb_raw) if nb_raw and str(nb_raw).isdigit() else None
    return VideoMetadata(width=width, height=height, fps=fps, nb_frames=nb_frames)
