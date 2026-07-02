"""SOFA HRIR loader (sofar) and UPOLA partitioned overlap-add binaural convolver."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import sofar
from scipy.signal import resample_poly
from scipy.spatial import cKDTree


def _spherical_to_unit_xyz(az_deg: np.ndarray, el_deg: np.ndarray) -> np.ndarray:
    """Convert spherical (azimuth, elevation) in degrees to 3D unit vectors."""
    az = np.radians(az_deg)
    el = np.radians(el_deg)
    cos_el = np.cos(el)
    return np.column_stack([cos_el * np.cos(az), cos_el * np.sin(az), np.sin(el)])


class SofaHRTFConvolver:
    """Uniformly Partitioned Overlap-Add (UPOLA) convolver with raised-cosine crossfade."""

    def __init__(
        self,
        sofa_path: Path | str,
        sample_rate: int = 48000,
        block_size: int = 256,
    ) -> None:
        self.sofa_path = Path(sofa_path)
        if not self.sofa_path.exists():
            raise FileNotFoundError(f"SOFA HRTF dataset not found: {self.sofa_path}")

        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.fft_size = 2 * self.block_size

        sofa = sofar.read_sofa(str(self.sofa_path), verify=False)
        irs = np.asarray(sofa.Data_IR, dtype=np.float64)
        if irs.ndim != 3 or irs.shape[1] != 2:
            raise ValueError(f"Expected Data_IR shape (M, 2, N), got {irs.shape}")

        sofa_fs = int(round(float(np.asarray(sofa.Data_SamplingRate).item())))
        if sofa_fs != self.sample_rate:
            g = math.gcd(self.sample_rate, sofa_fs)
            up = self.sample_rate // g
            down = sofa_fs // g
            irs = resample_poly(irs, up, down, axis=-1)

        src_pos = np.asarray(sofa.SourcePosition, dtype=np.float64)
        unit_vecs = _spherical_to_unit_xyz(src_pos[:, 0], src_pos[:, 1])
        self._kdtree = cKDTree(unit_vecs)
        self._irs = irs
        self.num_measurements = irs.shape[0]
        self.ir_length = irs.shape[2]

        # Pad HRIRs to an integer number of partitions P of length block_size
        self.num_partitions = int(math.ceil(self.ir_length / self.block_size))
        padded_len = self.num_partitions * self.block_size
        padded = np.zeros((self.num_measurements, 2, padded_len), dtype=np.float64)
        padded[:, :, : self.ir_length] = irs

        # Precompute partitioned FFT spectra: shape (M, P, fft_size//2 + 1)
        blocks = padded.reshape(self.num_measurements, 2, self.num_partitions, self.block_size)
        self._H_left = np.fft.rfft(blocks[:, 0, :, :], n=self.fft_size, axis=-1)
        self._H_right = np.fft.rfft(blocks[:, 1, :, :], n=self.fft_size, axis=-1)

        # Raised-cosine crossfade window over block_size
        n_idx = np.arange(self.block_size, dtype=np.float64)
        self._fade_in = 0.5 * (1.0 - np.cos(math.pi * (n_idx + 0.5) / float(self.block_size)))
        self._fade_out = 1.0 - self._fade_in

        # Streaming UPOLA state
        n_bins = self.fft_size // 2 + 1
        self._fdl = np.zeros((self.num_partitions, n_bins), dtype=np.complex128)
        self._fdl_prev = np.zeros((self.num_partitions, n_bins), dtype=np.complex128)
        self._overlap_left = np.zeros(self.block_size, dtype=np.float64)
        self._overlap_right = np.zeros(self.block_size, dtype=np.float64)
        self._prev_idx: int | None = None

    def reset(self) -> None:
        """Reset streaming FDL and overlap-add state."""
        self._fdl.fill(0.0)
        self._fdl_prev.fill(0.0)
        self._overlap_left.fill(0.0)
        self._overlap_right.fill(0.0)
        self._prev_idx = None

    def lookup_hrir_index(self, theta_rad: float, phi_rad: float) -> int:
        """Find nearest SOFA HRIR measurement for camera-convention (theta, phi).

        Camera convention: theta > 0 is right, phi > 0 is up.
        SOFA SimpleFreeFieldHRIR: az > 0 is left, so sofa_az = -theta.
        """
        sofa_az_deg = math.degrees(-theta_rad)
        sofa_el_deg = math.degrees(phi_rad)
        vec = _spherical_to_unit_xyz(np.array([sofa_az_deg]), np.array([sofa_el_deg]))[0]
        _, idx = self._kdtree.query(vec)
        return int(idx)

    def _convolve_fdl(self, fdl: np.ndarray, hrir_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        spec_l = np.sum(fdl * self._H_left[hrir_idx], axis=0)
        spec_r = np.sum(fdl * self._H_right[hrir_idx], axis=0)
        full_l = np.fft.irfft(spec_l, n=self.fft_size)
        full_r = np.fft.irfft(spec_r, n=self.fft_size)
        return full_l, full_r

    def process_block(self, mono_block: np.ndarray, theta_rad: float, phi_rad: float) -> np.ndarray:
        """Binauralize a mono block of length <= block_size at (theta, phi), returning (N, 2) float32."""
        x = np.asarray(mono_block, dtype=np.float64)
        n_in = len(x)
        if n_in == 0:
            return np.empty((0, 2), dtype=np.float32)
        if n_in > self.block_size:
            raise ValueError(f"Block length {n_in} exceeds configured block_size {self.block_size}")

        padded_x = np.zeros(self.block_size, dtype=np.float64)
        padded_x[:n_in] = x

        # Snapshot previous FDL before shifting in the current block
        self._fdl_prev[:] = self._fdl
        if self.num_partitions > 1:
            self._fdl[1:] = self._fdl[:-1]
        self._fdl[0] = np.fft.rfft(padded_x, n=self.fft_size)

        idx_curr = self.lookup_hrir_index(theta_rad, phi_rad)
        full_curr_l, full_curr_r = self._convolve_fdl(self._fdl, idx_curr)

        if self._prev_idx is None or idx_curr == self._prev_idx:
            out_l = self._overlap_left + full_curr_l[: self.block_size]
            out_r = self._overlap_right + full_curr_r[: self.block_size]
            self._overlap_left = full_curr_l[self.block_size :]
            self._overlap_right = full_curr_r[self.block_size :]
        else:
            # Exact linear-convolution transition: crossfade old HRIR output into new HRIR output
            full_old_l, full_old_r = self._convolve_fdl(self._fdl, self._prev_idx)
            out_old_l = self._overlap_left + full_old_l[: self.block_size]
            out_old_r = self._overlap_right + full_old_r[: self.block_size]

            tail_prev_new_l, tail_prev_new_r = self._convolve_fdl(self._fdl_prev, idx_curr)
            out_new_l = tail_prev_new_l[self.block_size :] + full_curr_l[: self.block_size]
            out_new_r = tail_prev_new_r[self.block_size :] + full_curr_r[: self.block_size]

            out_l = self._fade_out * out_old_l + self._fade_in * out_new_l
            out_r = self._fade_out * out_old_r + self._fade_in * out_new_r
            self._overlap_left = full_curr_l[self.block_size :]
            self._overlap_right = full_curr_r[self.block_size :]

        self._prev_idx = idx_curr
        stereo = np.column_stack([out_l[:n_in], out_r[:n_in]]).astype(np.float32)
        return stereo
