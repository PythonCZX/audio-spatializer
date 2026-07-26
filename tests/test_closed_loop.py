"""Closed-loop analytical QA suite for the video-driven 3D acoustic spatializer."""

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


@pytest.fixture(scope="module")
def qa_report():
    report: Dict[str, Any] = {
        "checks": {},
        "overall_passed": False,
    }
    yield report
    checks = report["checks"]
    expected_keys = {
        "canonical_passby",
        "anti_panning_hrtf",
        "randomized_perturbation",
    }
    report["overall_passed"] = (
        expected_keys.issubset(checks.keys())
        and all(bool(v.get("passed", False)) for v in checks.values())
    )
    QA_REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def test_canonical_passby_end_to_end(tmp_path: Path, qa_report: Dict[str, Any]) -> None:
    """Verify full pipeline on 4s 60fps x=-15..+15m z=5m pass-by + 1000 Hz sine."""
    video_in = tmp_path / "canonical_in.mp4"
    audio_in = tmp_path / "canonical_sine.wav"
    output_mp4 = tmp_path / "canonical_out.mp4"
    traj_json = tmp_path / "canonical_traj.json"

    generate_passby_fixture(
        video_path=video_in,
        audio_path=audio_in,
        x_start=-15.0,
        x_end=15.0,
        z=5.0,
        duration_s=4.0,
        fps=FPS,
        fov_x_deg=DEFAULT_FOV_X_DEG,
        w_ref=W_REF,
        audio_kind="sine",
        freq_hz=1000.0,
    )

    _run_spatializer_cli(
        video_path=video_in,
        audio_path=audio_in,
        output_path=output_mp4,
        fov_deg=DEFAULT_FOV_X_DEG,
        ref_width=W_REF,
        target_lufs=-16.0,
        trajectory_out=traj_json,
    )

    # 1. Media format & loudness checks
    probe = _probe_media(output_mp4)
    streams = probe.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    assert len(video_streams) == 1, "Output MP4 must contain an intact video stream"
    assert len(audio_streams) == 1, "Output MP4 must contain an audio stream"
    assert int(video_streams[0]["width"]) == 1280
    assert int(video_streams[0]["height"]) == 720
    assert int(audio_streams[0]["channels"]) == 2
    assert int(audio_streams[0]["sample_rate"]) == SAMPLE_RATE

    lufs = _measure_ebur128_lufs(output_mp4)
    assert abs(lufs - (-16.0)) <= 1.5, f"Integrated loudness {lufs:.2f} LUFS out of [-17.5, -14.5]"

    # 2. Vision tracking accuracy check
    traj = json.loads(traj_json.read_text(encoding="utf-8"))
    frames = traj["frames"]
    assert len(frames) >= 238
    t_arr = np.array([f["t"] for f in frames], dtype=np.float64)
    theta_meas_deg = np.degrees(np.array([f["theta"] for f in frames], dtype=np.float64))
    r_meas = np.array([f["r"] for f in frames], dtype=np.float64)
    gt = analytical_passby(t_arr, x_start=-15.0, x_end=15.0, z=5.0, duration_s=4.0)
    mean_az_err_deg = float(np.mean(np.abs(theta_meas_deg - gt["theta_deg"])))
    dist_rmse_pct = float(np.sqrt(np.mean(((r_meas - gt["r"]) / gt["r"]) ** 2)) * 100.0)
    assert mean_az_err_deg < 0.5, f"Mean azimuth tracking error {mean_az_err_deg:.3f} deg >= 0.5 deg"
    assert dist_rmse_pct < 2.0, f"Distance tracking RMSE {dist_rmse_pct:.3f}% >= 2.0%"

    # 3. Waveform integrity & anti-click check
    stereo = _extract_stereo_audio(output_mp4)
    assert np.all(np.isfinite(stereo)), "Output waveform contains NaN or Inf"
    peak = float(np.max(np.abs(stereo)))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
    assert peak_dbfs < -1.0, f"Peak {peak_dbfs:.2f} dBFS exceeds -1.0 dBFS"

    interior = stereo[int(0.15 * SAMPLE_RATE) : int(3.85 * SAMPLE_RATE)]
    max_d2 = float(np.max(np.abs(np.diff(interior, n=2, axis=0))))
    assert max_d2 < 0.05, f"Click/zipper transient detected: max |d2| = {max_d2:.5f}"

    # 4. Dynamic Doppler frequency check at t = 1.0, 2.0, 3.0 s
    f_1 = _measure_stft_freq(stereo, 1.0)
    f_2 = _measure_stft_freq(stereo, 2.0)
    f_3 = _measure_stft_freq(stereo, 3.0)
    exp_1 = float(analytical_passby(1.0)["f_doppler"])
    exp_2 = float(analytical_passby(2.0)["f_doppler"])
    exp_3 = float(analytical_passby(3.0)["f_doppler"])

    assert f_1 > 1005.0, f"Approaching f(1.0)={f_1:.2f} Hz <= 1005 Hz"
    assert abs(f_2 - 1000.0) < 2.0, f"CPA f(2.0)={f_2:.2f} Hz too far from 1000 Hz"
    assert f_3 < 995.0, f"Receding f(3.0)={f_3:.2f} Hz >= 995 Hz"
    assert abs(f_1 - exp_1) <= 1.5, f"f(1.0)={f_1:.2f} vs analytical {exp_1:.2f} Hz"
    assert abs(f_2 - exp_2) <= 1.5, f"f(2.0)={f_2:.2f} vs analytical {exp_2:.2f} Hz"
    assert abs(f_3 - exp_3) <= 1.5, f"f(3.0)={f_3:.2f} vs analytical {exp_3:.2f} Hz"

    qa_report["checks"]["canonical_passby"] = {
        "passed": True,
        "lufs": lufs,
        "mean_azimuth_error_deg": mean_az_err_deg,
        "distance_rmse_pct": dist_rmse_pct,
        "peak_dbfs": peak_dbfs,
        "max_second_derivative": max_d2,
        "f_1_0_hz": f_1,
        "f_1_0_expected_hz": exp_1,
        "f_2_0_hz": f_2,
        "f_2_0_expected_hz": exp_2,
        "f_3_0_hz": f_3,
        "f_3_0_expected_hz": exp_3,
    }


def test_anti_panning_hrtf_itd_ild(tmp_path: Path, qa_report: Dict[str, Any]) -> None:
    """Prove real SOFA HRTF convolution via GCC-PHAT ITD & ILD at theta = -45, 0, +45 deg."""
    metrics: Dict[str, Any] = {}
    for theta_deg in (-45.0, 0.0, 45.0):
        tag = f"theta_{int(theta_deg):+d}"
        video_in = tmp_path / f"{tag}.mp4"
        audio_in = tmp_path / f"{tag}.wav"
        output_mp4 = tmp_path / f"{tag}_out.mp4"

        generate_static_angle_fixture(
            video_path=video_in,
            audio_path=audio_in,
            theta_deg=theta_deg,
            z=5.0,
            duration_s=1.0,
            fps=FPS,
            fov_x_deg=DEFAULT_FOV_X_DEG,
            w_ref=W_REF,
            seed=42,
        )
        _run_spatializer_cli(
            video_path=video_in,
            audio_path=audio_in,
            output_path=output_mp4,
            fov_deg=DEFAULT_FOV_X_DEG,
            ref_width=W_REF,
            target_lufs=-16.0,
        )

        stereo = _extract_stereo_audio(output_mp4)
        steady = stereo[4000:-4000]
        itd_samples, ild_db = _measure_gcc_phat_itd_and_ild(steady[:, 0], steady[:, 1])
        woodworth = _woodworth_itd_samples(theta_deg)

        assert abs(itd_samples - woodworth) <= 2.0, (
            f"At theta={theta_deg}: ITD={itd_samples} samples vs Woodworth={woodworth:.2f}"
        )
        if theta_deg > 0:
            assert itd_samples >= 12, f"At theta=+45: ITD={itd_samples} < 12 (panning detected!)"
            assert ild_db > 3.0, f"At theta=+45: expected positive R/L ILD, got {ild_db:.2f} dB"
        elif theta_deg < 0:
            assert itd_samples <= -12, f"At theta=-45: ITD={itd_samples} > -12 (panning detected!)"
            assert ild_db < -3.0, f"At theta=-45: expected negative R/L ILD, got {ild_db:.2f} dB"
        else:
            assert abs(itd_samples) <= 2
            assert abs(ild_db) <= 1.0

        metrics[tag] = {
            "itd_samples": itd_samples,
            "woodworth_samples": woodworth,
            "ild_r_over_l_db": ild_db,
        }

    qa_report["checks"]["anti_panning_hrtf"] = {
        "passed": True,
        **metrics,
    }


def test_randomized_perturbation_anti_hardcoding(tmp_path: Path, qa_report: Dict[str, Any]) -> None:
    """Seeded right-to-left faster pass-by verifies ITD sign flip & proportional Doppler scaling."""
    rng = np.random.default_rng(20261213)
    duration_s = float(rng.uniform(2.6, 3.0))

    # 1. Right-to-left faster sine pass-by
    v_sine = tmp_path / "rtl_sine.mp4"
    a_sine = tmp_path / "rtl_sine.wav"
    o_sine = tmp_path / "rtl_sine_out.mp4"
    meta_sine = generate_passby_fixture(
        video_path=v_sine,
        audio_path=a_sine,
        x_start=15.0,
        x_end=-15.0,
        z=5.0,
        duration_s=duration_s,
        fps=FPS,
        fov_x_deg=DEFAULT_FOV_X_DEG,
        w_ref=W_REF,
        audio_kind="sine",
        freq_hz=1000.0,
    )
    actual_dur = meta_sine["duration_s"]
    _run_spatializer_cli(v_sine, a_sine, o_sine, fov_deg=DEFAULT_FOV_X_DEG, ref_width=W_REF)
    stereo_sine = _extract_stereo_audio(o_sine)

    t1 = 0.25 * actual_dur
    t2 = 0.50 * actual_dur
    t3 = 0.75 * actual_dur
    f1 = _measure_stft_freq(stereo_sine, t1)
    f2 = _measure_stft_freq(stereo_sine, t2)
    f3 = _measure_stft_freq(stereo_sine, t3)
    exp1 = float(analytical_passby(t1, x_start=15.0, x_end=-15.0, z=5.0, duration_s=actual_dur)["f_doppler"])
    exp2 = float(analytical_passby(t2, x_start=15.0, x_end=-15.0, z=5.0, duration_s=actual_dur)["f_doppler"])
    exp3 = float(analytical_passby(t3, x_start=15.0, x_end=-15.0, z=5.0, duration_s=actual_dur)["f_doppler"])

    assert abs(f1 - exp1) <= 1.5, f"Perturbed f({t1:.2f})={f1:.2f} vs {exp1:.2f} Hz"
    assert abs(f2 - exp2) <= 1.5, f"Perturbed f({t2:.2f})={f2:.2f} vs {exp2:.2f} Hz"
    assert abs(f3 - exp3) <= 1.5, f"Perturbed f({t3:.2f})={f3:.2f} vs {exp3:.2f} Hz"
    # Verify proportional Doppler scaling against canonical 4.0s speed
    canon_shift = float(analytical_passby(1.0)["f_doppler"]) - 1000.0
    assert (f1 - 1000.0) > canon_shift + 3.0, "Doppler shift did not scale up with faster pass-by"

    # 2. Right-to-left broadband noise pass-by: verify ITD flips from + (right) to - (left)
    v_noise = tmp_path / "rtl_noise.mp4"
    a_noise = tmp_path / "rtl_noise.wav"
    o_noise = tmp_path / "rtl_noise_out.mp4"
    generate_passby_fixture(
        video_path=v_noise,
        audio_path=a_noise,
        x_start=15.0,
        x_end=-15.0,
        z=5.0,
        duration_s=actual_dur,
        fps=FPS,
        fov_x_deg=DEFAULT_FOV_X_DEG,
        w_ref=W_REF,
        audio_kind="noise",
        seed=20261213,
    )
    _run_spatializer_cli(v_noise, a_noise, o_noise, fov_deg=DEFAULT_FOV_X_DEG, ref_width=W_REF)
    stereo_noise = _extract_stereo_audio(o_noise)

    # In right-to-left (x: +15 -> -15, z=5), theta=+45 deg (x=+5) is at t = (10/30)*actual_dur = T/3
    # and theta=-45 deg (x=-5) is at t = (20/30)*actual_dur = 2T/3.
    half_win = int(0.10 * SAMPLE_RATE)
    idx_pos45 = int(round((1.0 / 3.0) * actual_dur * SAMPLE_RATE))
    idx_neg45 = int(round((2.0 / 3.0) * actual_dur * SAMPLE_RATE))
    seg_first = stereo_noise[idx_pos45 - half_win : idx_pos45 + half_win]
    seg_second = stereo_noise[idx_neg45 - half_win : idx_neg45 + half_win]
    itd_first, _ = _measure_gcc_phat_itd_and_ild(seg_first[:, 0], seg_first[:, 1])
    itd_second, _ = _measure_gcc_phat_itd_and_ild(seg_second[:, 0], seg_second[:, 1])

    assert itd_first >= 12, f"Right-to-left first half (theta=+45) ITD={itd_first} < 12"
    assert itd_second <= -12, f"Right-to-left second half (theta=-45) ITD={itd_second} > -12"

    qa_report["checks"]["randomized_perturbation"] = {
        "passed": True,
        "duration_s": actual_dur,
        "f_approaching_hz": f1,
        "f_approaching_expected_hz": exp1,
        "f_cpa_hz": f2,
        "f_receding_hz": f3,
        "f_receding_expected_hz": exp3,
        "itd_rtl_first_half_samples": itd_first,
        "itd_rtl_second_half_samples": itd_second,
    }
