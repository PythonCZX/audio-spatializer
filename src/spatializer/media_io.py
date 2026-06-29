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


def measure_loudnorm_stats(
    stereo_pcm: np.ndarray,
    sample_rate: int = 48000,
    target_lufs: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> Optional[Dict[str, str]]:
    """Run loudnorm pass 1 over pipe to extract measured loudness JSON."""
    ffmpeg = find_binary("ffmpeg")
    af = f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}:print_format=json"
    cmd = [
        ffmpeg,
        "-nostats",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-af",
        af,
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        input=np.asarray(stereo_pcm, dtype=np.float32).tobytes(),
        capture_output=True,
        check=True,
    )
    stderr = proc.stderr.decode("utf-8", errors="replace")
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, flags=re.DOTALL)
    if not matches:
        return None
    stats = json.loads(matches[-1])
    for val in stats.values():
        if isinstance(val, str) and "inf" in val.lower():
            return None
    return {k: str(v) for k, v in stats.items()}


def _build_loudnorm_pass2_filter(
    stats: Optional[Dict[str, str]],
    target_lufs: float,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> str:
    if stats is None:
        return f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}"
    return (
        f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}"
        f":measured_I={stats['input_i']}"
        f":measured_TP={stats['input_tp']}"
        f":measured_LRA={stats['input_lra']}"
        f":measured_thresh={stats['input_thresh']}"
        f":offset={stats['target_offset']}"
        f":linear=true"
    )


def mux_binaural_output(
    video_path: Path,
    stereo_pcm: np.ndarray,
    output_path: Path,
    sample_rate: int = 48000,
    target_lufs: float = -16.0,
    hud_frames: Optional[Iterator[np.ndarray]] = None,
    video_meta: Optional[VideoMetadata] = None,
) -> None:
    """Mux video (stream-copied or HUD-rendered pipe) with two-pass loudnorm binaural audio."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pcm_f32 = np.ascontiguousarray(stereo_pcm, dtype=np.float32)
    stats = measure_loudnorm_stats(pcm_f32, sample_rate=sample_rate, target_lufs=target_lufs)
    af_pass2 = _build_loudnorm_pass2_filter(stats, target_lufs=target_lufs)
    ffmpeg = find_binary("ffmpeg")

    if hud_frames is None:
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-i",
            str(video_path),
            "-map",
            "1:v:0",
            "-map",
            "0:a:0",
            "-c:v",
            "copy",
            "-af",
            af_pass2,
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            str(sample_rate),
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        proc = subprocess.run(cmd, input=pcm_f32.tobytes(), capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg mux failed (code {proc.returncode}): {proc.stderr.decode('utf-8', errors='replace')}"
            )
        return

    if video_meta is None:
        raise ValueError("video_meta must be provided when hud_frames is used")

    # Dual OS pipes (video frames + audio PCM) via pass_fds to avoid any temp files
    vid_r, vid_w = os.pipe()
    aud_r, aud_w = os.pipe()
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{video_meta.width}x{video_meta.height}",
        "-r",
        f"{video_meta.fps:.6f}",
        "-i",
        f"pipe:{vid_r}",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "-i",
        f"pipe:{aud_r}",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-af",
        af_pass2,
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-ar",
        str(sample_rate),
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    proc = subprocess.Popen(
        cmd,
        pass_fds=(vid_r, aud_r),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    os.close(vid_r)
    os.close(aud_r)

    audio_err: list[BaseException] = []

    def _write_audio() -> None:
        try:
            with os.fdopen(aud_w, "wb") as f_aud:
                f_aud.write(pcm_f32.tobytes())
        except BaseException as exc:
            audio_err.append(exc)

    aud_thread = threading.Thread(target=_write_audio, daemon=True)
    aud_thread.start()

    try:
        with os.fdopen(vid_w, "wb") as f_vid:
            for frame in hud_frames:
                f_vid.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        aud_thread.join()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if audio_err:
            raise RuntimeError(f"Audio pipe write failed: {audio_err[0]}")
        if ret != 0:
            raise RuntimeError(f"FFmpeg HUD mux failed (code {ret}): {stderr}")
    except Exception:
        proc.kill()
        proc.wait()
        raise
