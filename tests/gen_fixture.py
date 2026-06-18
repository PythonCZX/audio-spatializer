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


def write_sine_wav(
    wav_path: Path,
    freq_hz: float = 1000.0,
    duration_s: float = 4.0,
    sample_rate: int = SAMPLE_RATE,
    amplitude: float = 0.5,
) -> None:
    """Write a deterministic float32 mono sine WAV."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(duration_s * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    signal = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    wavfile.write(str(wav_path), sample_rate, signal)


def write_noise_wav(
    wav_path: Path,
    duration_s: float = 1.0,
    sample_rate: int = SAMPLE_RATE,
    amplitude: float = 0.15,
    seed: int = 42,
) -> None:
    """Write a deterministic seeded float32 mono white-noise WAV."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(duration_s * sample_rate))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n_samples)
    noise = noise / (np.max(np.abs(noise)) + 1e-12) * amplitude
    wavfile.write(str(wav_path), sample_rate, noise.astype(np.float32))


def analytical_passby(
    t: np.ndarray | float,
    x_start: float = -15.0,
    x_end: float = 15.0,
    z: float = 5.0,
    duration_s: float = 4.0,
    f0: float = 1000.0,
    c: float = C_SOUND,
) -> Dict[str, np.ndarray | float]:
    """Closed-form 3D kinematics and Doppler frequency for a linear constant-z pass-by."""
    t_arr = np.asarray(t, dtype=np.float64)
    vx = (x_end - x_start) / duration_s
    x = x_start + vx * t_arr
    y = np.zeros_like(x)
    z_arr = np.full_like(x, z)
    r = np.hypot(x, z_arr)
    theta_rad = np.arctan2(x, z_arr)
    phi_rad = np.zeros_like(x)
    v_r = (x * vx) / r
    f_doppler = f0 * (c / (c + v_r))
    return {
        "x": x,
        "y": y,
        "z": z_arr,
        "r": r,
        "theta_rad": theta_rad,
        "theta_deg": np.degrees(theta_rad),
        "phi_rad": phi_rad,
        "v_r": v_r,
        "f_doppler": f_doppler,
    }


def generate_passby_fixture(
    video_path: Path,
    audio_path: Path,
    x_start: float = -15.0,
    x_end: float = 15.0,
    z: float = 5.0,
    duration_s: float = 4.0,
    fps: int = FPS,
    fov_x_deg: float = DEFAULT_FOV_X_DEG,
    w_ref: float = W_REF,
    audio_kind: str = "sine",
    freq_hz: float = 1000.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Generate deterministic linear pass-by MP4 + dry mono WAV."""
    n_frames = int(round(duration_s * fps))
    t_frames = np.arange(n_frames, dtype=np.float64) / float(fps)
    kin = analytical_passby(
        t_frames,
        x_start=x_start,
        x_end=x_end,
        z=z,
        duration_s=duration_s,
        f0=freq_hz,
    )
    positions = np.column_stack([kin["x"], kin["y"], kin["z"]])
    render_video_stream(
        video_path=video_path,
        positions_xyz=positions,
        fps=fps,
        width=WIDTH,
        height=HEIGHT,
        fov_x_deg=fov_x_deg,
        w_ref=w_ref,
    )
    actual_duration = n_frames / float(fps)
    if audio_kind == "sine":
        write_sine_wav(audio_path, freq_hz=freq_hz, duration_s=actual_duration, sample_rate=SAMPLE_RATE)
    elif audio_kind == "noise":
        write_noise_wav(audio_path, duration_s=actual_duration, sample_rate=SAMPLE_RATE, seed=seed)
    else:
        raise ValueError(f"Unsupported audio_kind: {audio_kind}")

    return {
        "x_start": float(x_start),
        "x_end": float(x_end),
        "z": float(z),
        "duration_s": float(actual_duration),
        "nominal_duration_s": float(duration_s),
        "fps": float(fps),
        "n_frames": float(n_frames),
        "fov_x_deg": float(fov_x_deg),
        "w_ref": float(w_ref),
        "width": float(WIDTH),
        "height": float(HEIGHT),
        "freq_hz": float(freq_hz),
    }


def generate_static_angle_fixture(
    video_path: Path,
    audio_path: Path,
    theta_deg: float,
    z: float = 5.0,
    duration_s: float = 1.0,
    fps: int = FPS,
    fov_x_deg: float = DEFAULT_FOV_X_DEG,
    w_ref: float = W_REF,
    seed: int = 42,
) -> Dict[str, float]:
    """Generate a stationary target at exact azimuth theta_deg paired with broadband noise."""
    n_frames = int(round(duration_s * fps))
    x_val = z * math.tan(math.radians(theta_deg))
    positions = np.tile(np.array([[x_val, 0.0, z]], dtype=np.float64), (n_frames, 1))
    render_video_stream(
        video_path=video_path,
        positions_xyz=positions,
        fps=fps,
        width=WIDTH,
        height=HEIGHT,
        fov_x_deg=fov_x_deg,
        w_ref=w_ref,
    )
    actual_duration = n_frames / float(fps)
    write_noise_wav(audio_path, duration_s=actual_duration, sample_rate=SAMPLE_RATE, seed=seed)
    return {
        "theta_deg": float(theta_deg),
        "z": float(z),
        "duration_s": float(actual_duration),
        "fov_x_deg": float(fov_x_deg),
        "w_ref": float(w_ref),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate frozen synthetic spatializer fixture.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts_fixture"), help="Output directory.")
    parser.add_argument("--fov", type=float, default=DEFAULT_FOV_X_DEG, help="Horizontal FOV in degrees.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "passby_4s.mp4"
    audio_path = out_dir / "sine_1khz_48k.wav"
    meta = generate_passby_fixture(
        video_path=video_path,
        audio_path=audio_path,
        x_start=-15.0,
        x_end=15.0,
        z=5.0,
        duration_s=4.0,
        fps=FPS,
        fov_x_deg=args.fov,
        w_ref=W_REF,
        audio_kind="sine",
        freq_hz=1000.0,
        seed=args.seed,
    )
    print(f"Generated fixture: {video_path} + {audio_path} ({meta})")


if __name__ == "__main__":
    main()
