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
