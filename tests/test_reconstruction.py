"""Unmodified audio through the causal streaming STFT."""

from __future__ import annotations

import numpy as np

from latenvox import (
    ALIGNMENT_LAG_SAMPLES,
    SAMPLE_RATE,
    SAMPLES_BEFORE_FIRST_CONTENT,
    WINDOW_SAMPLES,
)
from tests.support import render


def _tone(frequency_hz: float, sample_count: int) -> np.ndarray:
    time_s = np.arange(sample_count, dtype=np.float64) / SAMPLE_RATE
    return np.sin(2.0 * np.pi * frequency_hz * time_s)


def _snr_db(source: np.ndarray, rendered: np.ndarray) -> float:
    aligned = rendered[ALIGNMENT_LAG_SAMPLES:]
    edge = SAMPLES_BEFORE_FIRST_CONTENT
    reference = source[edge : len(source) - edge]
    estimate = aligned[edge : len(source) - edge]
    assert estimate.shape == reference.shape
    signal_power = float(np.dot(reference, reference))
    error = estimate - reference
    error_power = float(np.dot(error, error))
    return 10.0 * np.log10(signal_power / error_power)


def test_one_kilohertz_sine_reconstructs_above_60_db() -> None:
    assert 1000 / SAMPLE_RATE * WINDOW_SAMPLES == 20
    sample_count = SAMPLE_RATE * 2
    source = _tone(1000.0, sample_count)
    rendered = render(source)
    assert rendered.shape == source.shape
    assert rendered.dtype == np.float64
    assert _snr_db(source, rendered) > 60.0


def test_three_sines_reconstruct_above_60_db() -> None:
    sample_count = SAMPLE_RATE * 2
    source = (
        _tone(220.0, sample_count)
        + _tone(660.0, sample_count)
        + _tone(1400.0, sample_count)
    )
    rendered = render(source)
    assert rendered.dtype == np.float64
    assert _snr_db(source, rendered) > 60.0
