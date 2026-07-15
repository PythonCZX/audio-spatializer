"""Unit tests for DSP modules (impulse response, group delay, absorption, and kinematics)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import sofar

from spatializer.dsp.absorption import AirAbsorptionFilter
from spatializer.dsp.doppler import FractionalDelayDoppler
from spatializer.dsp.hrtf import SofaHRTFConvolver
from spatializer.vision.depth_proxy import focal_length_px, pinhole_project_to_3d
from spatializer.vision.kinematics import KalmanFilter3D
from tests.gen_fixture import DEFAULT_FOV_X_DEG, W_REF, generate_static_angle_fixture

REPO_ROOT = Path(__file__).resolve().parents[1]
SOFA_PATH = REPO_ROOT / "assets" / "kemar_hrtf.sofa"


def test_upola_impulse_response_and_energy_conservation() -> None:
    """UPOLA convolver reproduces resampled SOFA HRIR impulse response and conserves energy."""
    fs = 48000
    bs = 256
    conv = SofaHRTFConvolver(SOFA_PATH, sample_rate=fs, block_size=bs)

    theta = math.radians(45.0)
    phi = 0.0
    idx = conv.lookup_hrir_index(theta, phi)

    sofa = sofar.read_sofa(str(SOFA_PATH), verify=False)
    sofa_fs = int(round(float(np.asarray(sofa.Data_SamplingRate).item())))
    g = math.gcd(fs, sofa_fs)
    ref_ir = resample_poly(np.asarray(sofa.Data_IR[idx], dtype=np.float64), fs // g, sofa_fs // g, axis=-1)

    n_blocks = 6
    x = np.zeros(n_blocks * bs, dtype=np.float32)
    x[0] = 1.0

    chunks = [conv.process_block(x[b * bs : (b + 1) * bs], theta, phi) for b in range(n_blocks)]
    out = np.vstack(chunks)

    ir_len = ref_ir.shape[1]
    np.testing.assert_allclose(out[:ir_len, 0], ref_ir[0], atol=1e-6)
    np.testing.assert_allclose(out[:ir_len, 1], ref_ir[1], atol=1e-6)
    np.testing.assert_allclose(out[ir_len:], 0.0, atol=1e-6)

    # Energy conservation: impulse output energy equals HRIR L2 energy
    assert math.isclose(float(np.sum(out[:, 0] ** 2)), float(np.sum(ref_ir[0] ** 2)), rel_tol=1e-5)
    assert math.isclose(float(np.sum(out[:, 1] ** 2)), float(np.sum(ref_ir[1] ** 2)), rel_tol=1e-5)


def test_upola_crossfade_smoothness() -> None:
    """Rapid azimuth jump across adjacent blocks triggers click-free raised-cosine crossfade."""
    fs = 48000
    bs = 256
    conv = SofaHRTFConvolver(SOFA_PATH, sample_rate=fs, block_size=bs)

    t = np.arange(8 * bs, dtype=np.float64) / fs
    sine = (0.3 * np.sin(2.0 * math.pi * 1000.0 * t)).astype(np.float32)

    blocks = []
    for b in range(8):
        theta = math.radians(-45.0 if b < 4 else 45.0)
        blocks.append(conv.process_block(sine[b * bs : (b + 1) * bs], theta, 0.0))
    out = np.vstack(blocks)

    assert np.all(np.isfinite(out))
    # Skip initial startup transient block; verify no step click at block 4 boundary
    d2 = np.max(np.abs(np.diff(out[bs:], n=2, axis=0)))
    assert d2 < 0.05


def test_fractional_delay_group_delay_accuracy() -> None:
    """Cubic Lagrange delay line achieves sub-sample phase/group delay accuracy."""
    fs = 48000
    c = 343.0
    delay_line = FractionalDelayDoppler(sample_rate=fs, speed_of_sound=c)

    # Test fractional delay tau = 1399.417 samples (r = 10.0 m)
    r_m = 10.0
    expected_tau = (r_m / c) * fs
    n_samples = 8192
    f0 = 1000.0
    n = np.arange(n_samples, dtype=np.float64)
    x = np.sin(2.0 * math.pi * f0 * n / fs).astype(np.float32)
    r_arr = np.full(n_samples, r_m, dtype=np.float64)
    y = delay_line.process_block(x, r_arr).astype(np.float64)

    # Measure phase difference and RMS over an exact integer number of 1000 Hz periods (100 * 48 = 4800)
    seg_x = x[2400:7200].astype(np.float64)
    seg_y = y[2400:7200]
    ref_cos = np.cos(2.0 * math.pi * f0 * n[2400:7200] / fs)
    ref_sin = np.sin(2.0 * math.pi * f0 * n[2400:7200] / fs)
    # Lock-in quadrature demodulation
    px = np.mean(seg_x * ref_sin) + 1j * np.mean(seg_x * ref_cos)
    py = np.mean(seg_y * ref_sin) + 1j * np.mean(seg_y * ref_cos)
    phase_diff = np.angle(px / py)  # positive means y lags x
    if phase_diff < 0:
        phase_diff += 2.0 * math.pi
    measured_mod_tau = (phase_diff / (2.0 * math.pi)) * (fs / f0)
    expected_mod_tau = expected_tau % (fs / f0)
    err_samples = abs(measured_mod_tau - expected_mod_tau)
    assert err_samples < 0.02, f"Fractional phase delay error {err_samples:.4f} samples"
    assert abs(np.sqrt(np.mean(seg_y**2)) / np.sqrt(np.mean(seg_x**2)) - 1.0) < 1e-3


def test_air_absorption_monotonic_attenuation() -> None:
    """Cutoff frequency and high-frequency energy decrease monotonically with distance."""
    fs = 48000
    t = np.arange(4096, dtype=np.float64) / fs
    high_tone = np.sin(2.0 * math.pi * 10000.0 * t).astype(np.float32)
    dc_sig = np.ones(4096, dtype=np.float32)

    energies = []
    cutoffs = []
    for dist in (1.0, 15.0, 50.0):
        filt = AirAbsorptionFilter(sample_rate=fs)
        cutoffs.append(filt.cutoff_hz(dist))
        y_hi = filt.process_block(high_tone, dist)
        energies.append(float(np.mean(y_hi[1024:] ** 2)))

        filt_dc = AirAbsorptionFilter(sample_rate=fs)
        y_dc = filt_dc.process_block(dc_sig, dist)
        assert abs(float(y_dc[-1]) - 1.0) < 1e-5

    assert cutoffs[0] > cutoffs[1] > cutoffs[2]
    assert energies[0] > energies[1] > energies[2]


def test_kalman_and_pinhole_projection() -> None:
    """Pinhole projection and 6-state Kalman RTS smoother attenuate noise accurately."""
    fx = focal_length_px(1280, 90.0)
    assert math.isclose(fx, 640.0, rel_tol=1e-9)
    x, y, z, theta, phi = pinhole_project_to_3d(960.0, 360.0, 128.0, 1280, 720, fx, ref_width_m=1.0)
    assert math.isclose(z, 5.0, rel_tol=1e-6)
    assert math.isclose(x, 2.5, rel_tol=1e-6)
    assert math.isclose(y, 0.0, abs_tol=1e-9)
    assert math.isclose(math.degrees(theta), math.degrees(math.atan2(320.0, 640.0)), rel_tol=1e-6)
    assert math.isclose(phi, 0.0, abs_tol=1e-9)

    rng = np.random.default_rng(7)
    times = np.arange(120, dtype=np.float64) / 60.0
    gt_xyz = np.column_stack([-5.0 + 5.0 * times, np.zeros_like(times), np.full_like(times, 5.0)])
    noisy_xyz = gt_xyz + rng.normal(0.0, 0.05, size=gt_xyz.shape)
    smoothed = KalmanFilter3D(process_accel_std=1.0, meas_pos_std=0.05).smooth(times, noisy_xyz)
    raw_rmse = float(np.sqrt(np.mean((noisy_xyz - gt_xyz) ** 2)))
    smooth_rmse = float(np.sqrt(np.mean((smoothed[:, :3] - gt_xyz) ** 2)))
    assert smooth_rmse < 0.5 * raw_rmse


def test_hud_mode_end_to_end(tmp_path: Path) -> None:
    """Verify --hud mode renders telemetry overlay and dual-pipes video+audio to MP4."""
    import os
    import subprocess
    import sys

    v_in = tmp_path / "hud_in.mp4"
    a_in = tmp_path / "hud_in.wav"
    out_mp4 = tmp_path / "hud_out.mp4"
    generate_static_angle_fixture(
        video_path=v_in,
        audio_path=a_in,
        theta_deg=30.0,
        z=5.0,
        duration_s=0.4,
        fov_x_deg=DEFAULT_FOV_X_DEG,
        w_ref=W_REF,
    )
    env = os.environ.copy()
    venv_bin = str(Path(sys.prefix) / "bin")
    env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "spatializer.cli",
            "--video",
            str(v_in),
            "--audio",
            str(a_in),
            "--output",
            str(out_mp4),
            "--fov",
            str(DEFAULT_FOV_X_DEG),
            "--ref-width",
            str(W_REF),
            "--sofa",
            str(SOFA_PATH),
            "--hud",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"HUD CLI failed: {proc.stderr}"
    assert out_mp4.exists() and out_mp4.stat().st_size > 1024


def test_readme_cli_syntax(tmp_path: Path) -> None:
    """Verify the README usage syntax: spatializer <video> <audio> --hrtf <path.sofa> -o <out>."""
    import os
    import subprocess
    import sys

    v_in = tmp_path / "readme_in.mp4"
    a_in = tmp_path / "readme_in.wav"
    out_mp4 = tmp_path / "readme_out.mp4"
    generate_static_angle_fixture(
        video_path=v_in,
        audio_path=a_in,
        theta_deg=25.0,
        z=5.0,
        duration_s=0.4,
        fov_x_deg=DEFAULT_FOV_X_DEG,
        w_ref=W_REF,
    )
    env = os.environ.copy()
    venv_bin = str(Path(sys.prefix) / "bin")
    env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "spatializer.cli",
            str(v_in),
            str(a_in),
            "--hrtf",
            str(SOFA_PATH),
            "-o",
            str(out_mp4),
            "--fov",
            str(DEFAULT_FOV_X_DEG),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"README CLI syntax failed: {proc.stderr}"
    assert out_mp4.exists() and out_mp4.stat().st_size > 1024


def test_lk_optical_flow_fallback() -> None:
    """Verify ObjectTracker._lk_fallback tracks textured translation cleanly."""
    import cv2
    from spatializer.vision.tracker import ObjectTracker

    rng = np.random.default_rng(123)
    bg = rng.integers(30, 80, size=(240, 320), dtype=np.uint8)
    patch = rng.integers(140, 240, size=(40, 40), dtype=np.uint8)
    f0 = bg.copy()
    f0[100:140, 80:120] = patch
    f1 = bg.copy()
    f1[105:145, 92:132] = patch

    tracker = ObjectTracker()
    lk_box = tracker._lk_fallback(f0, f1, (80.0, 100.0, 40.0, 40.0))
    assert lk_box is not None
    nx, ny, nw, nh = lk_box
    assert abs(nx - 92.0) <= 2.5
    assert abs(ny - 105.0) <= 2.5
    assert nw == 40.0 and nh == 40.0

