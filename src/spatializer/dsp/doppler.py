"""Time-varying fractional-delay Doppler line with 4-point cubic Lagrange interpolation."""

from __future__ import annotations

import numpy as np


class FractionalDelayDoppler:
    """Ring-buffer fractional delay line implementing tau[n] = (r[n] / c) * fs."""

    def __init__(
        self,
        sample_rate: int = 48000,
        speed_of_sound: float = 343.0,
        max_delay_samples: int = 65536,
    ) -> None:
        if max_delay_samples < 16 or (max_delay_samples & (max_delay_samples - 1)) != 0:
            raise ValueError("max_delay_samples must be a power of 2 >= 16")
        self.sample_rate = int(sample_rate)
        self.speed_of_sound = float(speed_of_sound)
        self.capacity = int(max_delay_samples)
        self._mask = self.capacity - 1
        self._buffer = np.zeros(self.capacity, dtype=np.float64)
        self._write_idx = 0

    def reset(self) -> None:
        """Clear delay line state."""
        self._buffer.fill(0.0)
        self._write_idx = 0

    def process_block(self, samples: np.ndarray, distances_m: np.ndarray) -> np.ndarray:
        """Process a mono block with per-sample distances r[n] using cubic Lagrange interpolation."""
        x = np.asarray(samples, dtype=np.float64)
        r = np.asarray(distances_m, dtype=np.float64)
        n_samp = len(x)
        if len(r) != n_samp:
            raise ValueError(f"samples length ({n_samp}) != distances_m length ({len(r)})")
        if n_samp == 0:
            return np.empty(0, dtype=np.float32)

        # Write incoming samples into circular buffer
        indices_w = (self._write_idx + np.arange(n_samp)) & self._mask
        self._buffer[indices_w] = x

        # Propagation delay tau[n] in samples, clamped safely inside buffer capacity
        tau = (r / self.speed_of_sound) * float(self.sample_rate)
        tau = np.clip(tau, 1.0, float(self.capacity - 4))

        m_int = np.floor(tau).astype(np.int64)
        mu = tau - m_int

        # Read indices for k in {-1, 0, +1, +2}: x[n - M - k]
        base = self._write_idx + np.arange(n_samp, dtype=np.int64) - m_int
        x_m1 = self._buffer[(base + 1) & self._mask]
        x_0 = self._buffer[base & self._mask]
        x_p1 = self._buffer[(base - 1) & self._mask]
        x_p2 = self._buffer[(base - 2) & self._mask]

        # 4-point cubic Lagrange weights
        w_m1 = (-1.0 / 6.0) * mu * (mu - 1.0) * (mu - 2.0)
        w_0 = 0.5 * (mu + 1.0) * (mu - 1.0) * (mu - 2.0)
        w_p1 = -0.5 * (mu + 1.0) * mu * (mu - 2.0)
        w_p2 = (1.0 / 6.0) * (mu + 1.0) * mu * (mu - 1.0)

        y = w_m1 * x_m1 + w_0 * x_0 + w_p1 * x_p1 + w_p2 * x_p2
        self._write_idx = (self._write_idx + n_samp) & self._mask
        return y.astype(np.float32)
