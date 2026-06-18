"""Closed-loop analytical QA suite."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

from tests.gen_fixture import (
    C_SOUND,
    DEFAULT_FOV_X_DEG,
    FPS,
    HEAD_RADIUS_M,
    SAMPLE_RATE,
    W_REF,
    analytical_passby,
    generate_passby_fixture,
    generate_static_angle_fixture,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SOFA_PATH = REPO_ROOT / "assets" / "kemar_hrtf.sofa"
QA_REPORT_PATH = REPO_ROOT / "qa_report.json"


def _find_tool(name: str) -> str:
    for candidate_dir in (Path(sys.prefix) / "bin", Path(sys.executable).parent):
        candidate = candidate_dir / name
        if candidate.exists():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"{name} executable not found in venv or PATH")


def _run_spatializer_cli(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    fov_deg: float = DEFAULT_FOV_X_DEG,
    ref_width: float = W_REF,
    target_lufs: float = -16.0,
    trajectory_out: Path | None = None,
) -> None:
    env = os.environ.copy()
    venv_bin = str(Path(sys.prefix) / "bin")
    env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"

    cmd = [
        sys.executable,
        "-m",
        "spatializer.cli",
        "--video",
        str(video_path),
        "--audio",
        str(audio_path),
        "--output",
        str(output_path),
        "--fov",
        str(fov_deg),
        "--ref-width",
        str(ref_width),
        "--sofa",
        str(SOFA_PATH),
        "--target-lufs",
        str(target_lufs),
    ]
    if trajectory_out is not None:
        cmd.extend(["--trajectory-out", str(trajectory_out)])

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"spatializer CLI failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _extract_stereo_audio(mp4_path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    ffmpeg_bin = _find_tool("ffmpeg")
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(mp4_path),
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    audio = np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, 2)
    return audio


def _probe_media(mp4_path: Path) -> Dict[str, Any]:
    ffprobe_bin = _find_tool("ffprobe")
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,channels,sample_rate,nb_frames",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _measure_ebur128_lufs(mp4_path: Path) -> float:
    ffmpeg_bin = _find_tool("ffmpeg")
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostats",
            "-i",
            str(mp4_path),
            "-af",
            "ebur128=framelog=verbose",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    matches = re.findall(r"I:\s+(-?\d+(?:\.\d+)?)\s+LUFS", proc.stderr)
    if not matches:
        raise RuntimeError(f"Could not parse EBU R128 integrated loudness from ffmpeg stderr:\n{proc.stderr}")
    return float(matches[-1])


def _measure_stft_freq(
    stereo: np.ndarray,
    center_time_s: float,
    sample_rate: int = SAMPLE_RATE,
    win_size: int = 8192,
    nfft: int = 32768,
) -> float:
    center_idx = int(round(center_time_s * sample_rate))
    half = win_size // 2
    start = max(0, center_idx - half)
    end = min(len(stereo), start + win_size)
    start = end - win_size
    seg_l = stereo[start:end, 0].astype(np.float64)
    seg_r = stereo[start:end, 1].astype(np.float64)
    # Pick louder (ipsilateral) ear to avoid destructive phase cancellation across ears
    seg = seg_l if np.sum(seg_l**2) >= np.sum(seg_r**2) else seg_r

    window = np.hanning(win_size)
    spec = np.abs(np.fft.rfft(seg * window, n=nfft))
    mag_db = 20.0 * np.log10(np.maximum(spec, 1e-12))

    # Restrict search to physically plausible Doppler band around 1000 Hz
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sample_rate)
    mask = (freqs >= 850.0) & (freqs <= 1150.0)
    valid_indices = np.where(mask)[0]
    k_rel = int(np.argmax(mag_db[valid_indices]))
    k = int(valid_indices[k_rel])

    if 0 < k < len(mag_db) - 1:
        y0, y1, y2 = mag_db[k - 1], mag_db[k], mag_db[k + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
    else:
        delta = 0.0
    return float((k + delta) * (sample_rate / float(nfft)))


def _measure_gcc_phat_itd_and_ild(
    left: np.ndarray,
    right: np.ndarray,
    max_shift_samples: int = 48,
) -> Tuple[int, float]:
    """Return (itd_samples, ild_r_over_l_db). Positive ITD means left lags right (source on right)."""
    l64 = left.astype(np.float64)
    r64 = right.astype(np.float64)
    n_fft = 1 << int(math.ceil(math.log2(2 * len(l64))))
    spec_l = np.fft.rfft(l64, n=n_fft)
    spec_r = np.fft.rfft(r64, n=n_fft)
    cross = spec_l * np.conj(spec_r)
    phat = cross / np.maximum(np.abs(cross), 1e-9)
    cc = np.fft.irfft(phat, n=n_fft)
    cc_shifted = np.concatenate((cc[-max_shift_samples:], cc[: max_shift_samples + 1]))
    lag = int(np.argmax(cc_shifted) - max_shift_samples)

    energy_l = float(np.mean(l64**2))
    energy_r = float(np.mean(r64**2))
    ild_db = float(10.0 * math.log10((energy_r + 1e-12) / (energy_l + 1e-12)))
    return lag, ild_db


def _woodworth_itd_samples(theta_deg: float, sample_rate: int = SAMPLE_RATE) -> float:
    theta_rad = math.radians(theta_deg)
    return (HEAD_RADIUS_M / C_SOUND) * (math.sin(theta_rad) + theta_rad) * sample_rate
