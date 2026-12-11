"""Causal decision-directed Wiener gain. Bins do not share state."""

from __future__ import annotations

import numpy as np


class DecisionDirectedWiener:
    """Real per-bin gain from the current spectrum and earlier frames."""

    ALPHA_DD = 0.98
    NOISE_UPDATE_RATE = 0.02
    GAMMA_UPDATE_THRESHOLD = 1.5
    G_MIN = 0.1
    BOOTSTRAP_FRAMES = 10

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Drop the noise estimate and the decision-directed memory."""
        self._noise_psd: np.ndarray | None = None
        self._prev_gain: np.ndarray | None = None
        self._prev_gamma: np.ndarray | None = None
        self._content_frames = 0

    def __call__(self, spectrum: np.ndarray) -> np.ndarray:
        """Return a float64 gain with one value per bin."""
        power = np.maximum(np.abs(spectrum) ** 2, 1e-12)
        if self._noise_psd is None:
            self._noise_psd = power.copy()
        elif self._content_frames < self.BOOTSTRAP_FRAMES:
            self._noise_psd = self._smooth_noise(power)
        else:
            gamma = power / self._noise_psd
            update = gamma < self.GAMMA_UPDATE_THRESHOLD
            if np.any(update):
                refreshed = self._smooth_noise(power)
                self._noise_psd = np.where(update, refreshed, self._noise_psd)
        self._content_frames += 1

        gamma = power / self._noise_psd
        if self._prev_gain is None or self._prev_gamma is None:
            prev_gain = np.ones(power.shape, dtype=np.float64)
            prev_gamma = np.ones(power.shape, dtype=np.float64)
        else:
            prev_gain = self._prev_gain
            prev_gamma = self._prev_gamma
        xi = self.ALPHA_DD * (prev_gain**2) * prev_gamma + (
            1.0 - self.ALPHA_DD
        ) * np.maximum(gamma - 1.0, 0.0)
        gain = np.clip(xi / (1.0 + xi), self.G_MIN, 1.0)
        self._prev_gain = gain
        self._prev_gamma = gamma
        return gain

    def _smooth_noise(self, power: np.ndarray) -> np.ndarray:
        rate = self.NOISE_UPDATE_RATE
        return (1.0 - rate) * self._noise_psd + rate * power
