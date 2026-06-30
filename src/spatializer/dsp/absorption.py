"""Distance-dependent 1st-order atmospheric air absorption filter."""

from __future__ import annotations

import math
import numpy as np


class AirAbsorptionFilter:
    """Dynamic 1-pole low-pass approximating ISO 9613-1 high-frequency air attenuation."""

    def __init__(
        self,
        sample_rate: int = 48000,
        ref_cutoff_hz: float = 20000.0,
        min_cutoff_hz: float = 1500.0,
        ref_distance_m: float = 1.0,
        attenuation_rate: float = 0.06,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.ref_cutoff_hz = float(ref_cutoff_hz)
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.ref_distance_m = float(ref_distance_m)
        self.attenuation_rate = float(attenuation_rate)
        self._y_prev = 0.0
        self._a_prev = self.pole_coeff(self.cutoff_hz(ref_distance_m))

    def reset(self) -> None:
        """Reset filter state."""
        self._y_prev = 0.0
        self._a_prev = self.pole_coeff(self.cutoff_hz(self.ref_distance_m))

    def cutoff_hz(self, distance_m: float) -> float:
        """Monotonically decreasing cutoff frequency f_c(r) in Hz."""
        excess_r = max(0.0, float(distance_m) - self.ref_distance_m)
        fc = self.ref_cutoff_hz / (1.0 + self.attenuation_rate * excess_r)
        return max(self.min_cutoff_hz, min(self.ref_cutoff_hz, fc))

    def pole_coeff(self, fc_hz: float) -> float:
        """Exponential 1-pole feedback coefficient a = exp(-2*pi*fc/fs)."""
        return math.exp(-2.0 * math.pi * float(fc_hz) / float(self.sample_rate))

    def process_block(self, samples: np.ndarray, distance_m: float) -> np.ndarray:
        """Filter a mono block smoothly, interpolating the pole coefficient across the block."""
        x = np.asarray(samples, dtype=np.float64)
        n = len(x)
        if n == 0:
            return np.empty(0, dtype=np.float32)

        fc = self.cutoff_hz(distance_m)
        a_target = self.pole_coeff(fc)
        a_ramp = np.linspace(self._a_prev, a_target, n, endpoint=True)

        y = np.empty(n, dtype=np.float64)
        y_prev = self._y_prev
        for i in range(n):
            a_i = float(a_ramp[i])
            y_prev = (1.0 - a_i) * float(x[i]) + a_i * y_prev
            y[i] = y_prev

        self._y_prev = y_prev
        self._a_prev = a_target
        return y.astype(np.float32)
