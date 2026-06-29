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
