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


def stream_video_frames(video_path: Path, meta: VideoMetadata) -> Iterator[np.ndarray]:
    """Stream raw BGR24 video frames from FFmpeg stdout pipe (zero temp files)."""
    ffmpeg = find_binary("ffmpeg")
    frame_bytes = meta.width * meta.height * 3
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape((meta.height, meta.width, 3)).copy()
        proc.stdout.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg video decode failed (code {ret}): {stderr}")
    except Exception:
        proc.kill()
        proc.wait()
        raise


def read_mono_audio(audio_path: Path, sample_rate: int = 48000) -> np.ndarray:
    """Decode input audio via FFmpeg pipe to 48 kHz mono float32 PCM."""
    ffmpeg = find_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()
