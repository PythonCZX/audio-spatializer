"""Block-based streaming DSP graph combining Doppler, absorption, attenuation, and HRTF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from spatializer.dsp.absorption import AirAbsorptionFilter
from spatializer.dsp.doppler import FractionalDelayDoppler
from spatializer.dsp.hrtf import SofaHRTFConvolver
from spatializer.vision.kinematics import TrajectorySample, resample_trajectory_to_blocks


@dataclass
class SpatializerDSPConfig:
    """Configuration parameters for the binaural DSP graph."""

    sofa_path: Path
    sample_rate: int = 48000
    block_size: int = 256
    speed_of_sound: float = 343.0
    ref_distance_m: float = 1.0
    min_distance_m: float = 0.5
    gain_smoothing_ms: float = 5.0


class SpatializerDSPEngine:
    """Block-based streaming binaural audio spatializer."""

    def __init__(self, config: SpatializerDSPConfig) -> None:
        self.config = config
        self.doppler = FractionalDelayDoppler(
            sample_rate=config.sample_rate,
            speed_of_sound=config.speed_of_sound,
        )
        self.absorption = AirAbsorptionFilter(
            sample_rate=config.sample_rate,
            ref_distance_m=config.ref_distance_m,
        )
        self.hrtf = SofaHRTFConvolver(
            sofa_path=config.sofa_path,
            sample_rate=config.sample_rate,
            block_size=config.block_size,
        )
        tau_sec = max(config.gain_smoothing_ms * 1e-3, 1e-4)
        self._gain_alpha = float(np.exp(-1.0 / (tau_sec * config.sample_rate)))

    def process(self, mono_audio: np.ndarray, video_trajectory: Sequence[TrajectorySample]) -> np.ndarray:
        """Process dry mono 48 kHz float32 PCM using the vision-derived 3D trajectory."""
        audio = np.asarray(mono_audio, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError(f"Expected mono 1D audio array, got shape {audio.shape}")
        n_samples = len(audio)
        if n_samples == 0:
            return np.empty((0, 2), dtype=np.float32)

        self.doppler.reset()
        self.absorption.reset()
        self.hrtf.reset()

        bs = self.config.block_size
        n_blocks = int(np.ceil(n_samples / bs))

        # Evaluate trajectory at block edges [0, bs, 2*bs, ..., n_blocks*bs] for C0 per-sample interpolation
        edge_times = (np.arange(n_blocks + 1, dtype=np.float64) * bs) / float(self.config.sample_rate)
        mid_times = ((np.arange(n_blocks, dtype=np.float64) + 0.5) * bs) / float(self.config.sample_rate)
        edge_samples = resample_trajectory_to_blocks(video_trajectory, edge_times)
        mid_samples = resample_trajectory_to_blocks(video_trajectory, mid_times)

        out = np.empty((n_samples, 2), dtype=np.float32)
        g_prev = self.config.ref_distance_m / max(edge_samples[0].r, self.config.min_distance_m)
        alpha = self._gain_alpha

        for b in range(n_blocks):
            s0 = b * bs
            s1 = min(s0 + bs, n_samples)
            block_len = s1 - s0
            chunk = audio[s0:s1]

            r0 = edge_samples[b].r
            r1 = edge_samples[b + 1].r
            frac = np.linspace(0.0, float(block_len) / float(bs), block_len, endpoint=False)
            r_per_sample = r0 + (r1 - r0) * frac

            # 1. Fractional-delay Doppler
            doppler_block = self.doppler.process_block(chunk, r_per_sample)

            # 2. Distance air absorption (mid-block distance)
            r_mid = mid_samples[b].r
            absorbed_block = self.absorption.process_block(doppler_block, r_mid)

            # 3. Inverse-square attenuation with 1-pole per-sample envelope smoothing
            target_gains = self.config.ref_distance_m / np.maximum(r_per_sample, self.config.min_distance_m)
            gains = np.empty(block_len, dtype=np.float64)
            g_cur = g_prev
            for i in range(block_len):
                g_cur = alpha * g_cur + (1.0 - alpha) * float(target_gains[i])
                gains[i] = g_cur
            g_prev = g_cur
            attenuated_block = (absorbed_block.astype(np.float64) * gains).astype(np.float32)

            # 4. Binaural UPOLA SOFA HRTF convolution
            stereo_block = self.hrtf.process_block(
                attenuated_block,
                theta_rad=mid_samples[b].theta,
                phi_rad=mid_samples[b].phi,
            )
            out[s0:s1] = stereo_block

        return out
