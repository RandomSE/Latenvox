"""48 kHz hops bridged onto the 16 kHz stream."""

from __future__ import annotations

import numpy as np

from latenvox.config import (
    HOP_SAMPLES,
    SAMPLE_RATE,
    WIDE_HOP_SAMPLES,
    WIDE_SAMPLE_RATE,
)
from latenvox.stream import StreamProcessor

_RATIO = WIDE_SAMPLE_RATE // SAMPLE_RATE
_TAPS = 47


def _lowpass() -> np.ndarray:
    """Unity-DC lowpass at the 16 kHz Nyquist, sampled at 48 kHz."""
    mid = _TAPS // 2
    bins = np.arange(_TAPS, dtype=np.float64) - mid
    cutoff = SAMPLE_RATE / (2.0 * WIDE_SAMPLE_RATE)
    raw = np.empty(_TAPS, dtype=np.float64)
    raw[mid] = 2.0 * cutoff
    nonzero = bins != 0.0
    raw[nonzero] = np.sin(2.0 * np.pi * cutoff * bins[nonzero]) / (np.pi * bins[nonzero])
    window = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(_TAPS) / (_TAPS - 1))
    taps = raw * window
    return taps / np.sum(taps)


class WidebandProcessor:
    """One 480-sample block in, one 480-sample block out. The model stays at 16 kHz."""

    def __init__(self, processor: StreamProcessor | None = None) -> None:
        self.processor = StreamProcessor() if processor is None else processor
        self._taps = _lowpass()
        self._up_taps = self._taps * _RATIO
        self._state = np.zeros(len(self._taps) - 1, dtype=np.float64)
        self._up_state = np.zeros(len(self._up_taps) - 1, dtype=np.float64)

    def reset(self) -> None:
        """Clear the resample memory and the narrow processor."""
        self._state.fill(0.0)
        self._up_state.fill(0.0)
        reset = getattr(self.processor, "reset", None)
        if callable(reset):
            reset()

    def process_block(self, block: np.ndarray) -> np.ndarray:
        """Decimate, run the 16 kHz hop, and lowpass the zero-inserted hop."""
        samples = np.asarray(block)
        if samples.shape != (WIDE_HOP_SAMPLES,) or samples.dtype != np.float64:
            raise ValueError(
                f"block must have shape ({WIDE_HOP_SAMPLES},) and dtype float64"
            )
        filtered = self._filter(samples)
        narrow = np.array(filtered[::_RATIO], dtype=np.float64, copy=True)
        if narrow.shape != (HOP_SAMPLES,):
            raise ValueError("decimated hop lost the 16 kHz length")
        enhanced = np.asarray(self.processor.process_block(narrow), dtype=np.float64)
        return self._upsample(enhanced)

    def _filter(self, block: np.ndarray) -> np.ndarray:
        data = np.concatenate((self._state, block))
        filtered = np.convolve(data, self._taps, mode="valid")
        self._state = data[-(len(self._taps) - 1) :].copy()
        return filtered

    def _upsample(self, narrow: np.ndarray) -> np.ndarray:
        stuffed = np.zeros(narrow.shape[0] * _RATIO, dtype=np.float64)
        stuffed[::_RATIO] = narrow
        data = np.concatenate((self._up_state, stuffed))
        filtered = np.convolve(data, self._up_taps, mode="valid")
        self._up_state = data[-(len(self._up_taps) - 1) :].copy()
        return filtered
