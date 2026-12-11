"""Causal sqrt-Hann overlap-add. An optional real gain sits on the current frame."""

from __future__ import annotations

import numpy as np

from latenvox.config import (
    HOP_SAMPLES,
    SAMPLES_BEFORE_FIRST_CONTENT,
    WINDOW_SAMPLES,
)


def _periodic_sqrt_hann(length: int) -> np.ndarray:
    bins = np.arange(length, dtype=np.float64)
    return np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * bins / length))


class StreamProcessor:
    """160-sample blocks in, 160-sample blocks out, float64."""

    def __init__(self, gain: object | None = None) -> None:
        self._gain = gain
        self._window = _periodic_sqrt_hann(WINDOW_SAMPLES)
        self._hann = self._window * self._window
        self._buffer = np.zeros(WINDOW_SAMPLES, dtype=np.float64)
        self._accumulator = np.zeros(WINDOW_SAMPLES, dtype=np.float64)
        self._windowed = np.empty(WINDOW_SAMPLES, dtype=np.float64)
        self._spectrum = np.empty(WINDOW_SAMPLES // 2 + 1, dtype=np.complex128)
        self._weighted = np.empty(WINDOW_SAMPLES // 2 + 1, dtype=np.complex128)
        self._synthesized = np.empty(WINDOW_SAMPLES, dtype=np.float64)
        self._hop = np.empty(HOP_SAMPLES, dtype=np.float64)
        self._accepted = 0
        self._scaled_partial_cola = False

    def release(self) -> None:
        """Let the gain thaw a heap it froze for the hop budget."""
        release = getattr(self._gain, "release_heap", None)
        if callable(release):
            release()

    def reset(self) -> None:
        """Clear the history, the overlap-add accumulator, the accepted count, and gain state."""
        self._buffer.fill(0.0)
        self._accumulator.fill(0.0)
        self._accepted = 0
        self._scaled_partial_cola = False
        reset_gain = getattr(self._gain, "reset", None)
        if callable(reset_gain):
            reset_gain()

    def _gain_weights(self, spectrum: np.ndarray) -> np.ndarray:
        gain = self._gain
        raw = gain(spectrum) if callable(gain) else gain
        weights = np.asarray(raw, dtype=np.float64)
        if weights.shape != spectrum.shape:
            raise ValueError(
                f"gain must have shape {spectrum.shape} and dtype float64"
            )
        return weights

    def process_block(self, block: np.ndarray) -> np.ndarray:
        """Return the next causal hop. Shape (160,) float64 in and out.

        The returned array is reused on the next call. Copy it to keep it.
        """
        samples = np.asarray(block)
        if samples.shape != (HOP_SAMPLES,) or samples.dtype != np.float64:
            raise ValueError(
                f"block must have shape ({HOP_SAMPLES},) and dtype float64"
            )
        if self._accepted < SAMPLES_BEFORE_FIRST_CONTENT:
            start = self._accepted
            self._buffer[start : start + HOP_SAMPLES] = samples
        else:
            self._buffer[:HOP_SAMPLES] = self._buffer[HOP_SAMPLES:]
            self._buffer[HOP_SAMPLES:] = samples
        self._accepted += HOP_SAMPLES
        if self._accepted < SAMPLES_BEFORE_FIRST_CONTENT:
            return np.zeros(HOP_SAMPLES, dtype=np.float64)

        np.multiply(self._buffer, self._window, out=self._windowed)
        np.fft.rfft(self._windowed, out=self._spectrum)
        if self._gain is not None:
            np.multiply(self._spectrum, self._gain_weights(self._spectrum), out=self._weighted)
            spectrum = self._weighted
        else:
            spectrum = self._spectrum
        np.fft.irfft(spectrum, n=WINDOW_SAMPLES, out=self._synthesized)
        self._synthesized *= self._window
        self._accumulator += self._synthesized
        np.copyto(self._hop, self._accumulator[:HOP_SAMPLES])
        if not self._scaled_partial_cola:
            # One frame is in flight, so the emitted half sums to hann[:hop].
            # Index 0 of that Hann is 0, and there is no previous frame to cover it.
            self._hop[0] = 0.0
            self._hop[1:] /= self._hann[1:HOP_SAMPLES]
            self._scaled_partial_cola = True
        self._accumulator[:HOP_SAMPLES] = self._accumulator[HOP_SAMPLES:]
        self._accumulator[HOP_SAMPLES:] = 0.0
        return self._hop
