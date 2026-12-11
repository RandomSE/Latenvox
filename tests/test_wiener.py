"""Causal decision-directed Wiener gain on the phase 1 stream."""

from __future__ import annotations

import time

import numpy as np

from latenvox import (
    ALIGNMENT_LAG_SAMPLES,
    HOP_SAMPLES,
    SAMPLE_RATE,
    SAMPLES_BEFORE_FIRST_CONTENT,
    WINDOW_SAMPLES,
    DecisionDirectedWiener,
    StreamProcessor,
    si_sdr_db,
)
from tests.support import process_hops, render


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


def _summed_speech(sample_count: int) -> np.ndarray:
    return 0.2 * (
        _tone(220.0, sample_count)
        + _tone(660.0, sample_count)
        + _tone(1400.0, sample_count)
    )


def _stationary_mixture(seed: int, noise_scale: float) -> tuple[np.ndarray, np.ndarray]:
    length = 40000
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(length).astype(np.float64) * noise_scale
    clean = np.zeros(length, dtype=np.float64)
    clean[8000:] = _summed_speech(32000)
    return clean, clean + noise


def _aligned_slice(
    source: np.ndarray,
    rendered: np.ndarray,
    start: int,
    tail: int,
) -> tuple[np.ndarray, np.ndarray]:
    aligned = rendered[ALIGNMENT_LAG_SAMPLES:]
    stop = len(source) - tail
    reference = source[start:stop]
    estimate = aligned[start:stop]
    assert estimate.shape == reference.shape
    return reference, estimate


def test_fixed_wiener_coefficients() -> None:
    assert DecisionDirectedWiener.ALPHA_DD == 0.98
    assert DecisionDirectedWiener.G_MIN == 0.1
    assert DecisionDirectedWiener.BOOTSTRAP_FRAMES == 10


def test_all_ones_gain_reconstructs_one_kilohertz_sine() -> None:
    weights = np.ones(WINDOW_SAMPLES // 2 + 1, dtype=np.float64)
    assert weights.shape == (161,)
    sample_count = SAMPLE_RATE * 2
    source = _tone(1000.0, sample_count)
    rendered = render(source, StreamProcessor(gain=weights))
    assert rendered.shape == source.shape
    assert rendered.dtype == np.float64
    assert _snr_db(source, rendered) > 60.0


def test_wiener_ignores_future_hops() -> None:
    hop_count = 24
    source = np.random.default_rng(7).standard_normal(hop_count * HOP_SAMPLES)
    source = source.astype(np.float64)
    for boundary_hops in (1, 2, 4, 9, 15):
        boundary = boundary_hops * HOP_SAMPLES
        altered = source.copy()
        altered[boundary:] = source[boundary:] + 1.0
        original_blocks = process_hops(
            source,
            StreamProcessor(gain=DecisionDirectedWiener()),
        )
        altered_blocks = process_hops(
            altered,
            StreamProcessor(gain=DecisionDirectedWiener()),
        )
        for index in range(boundary_hops):
            np.testing.assert_array_equal(original_blocks[index], altered_blocks[index])
        changed = any(
            not np.array_equal(original_blocks[index], altered_blocks[index])
            for index in range(boundary_hops, hop_count)
        )
        assert changed


def test_reset_clears_wiener_state() -> None:
    rng = np.random.default_rng(11)
    warmup = rng.standard_normal(30 * HOP_SAMPLES).astype(np.float64)
    prefix = rng.standard_normal(20 * HOP_SAMPLES).astype(np.float64)
    used = StreamProcessor(gain=DecisionDirectedWiener())
    fresh = StreamProcessor(gain=DecisionDirectedWiener())
    process_hops(warmup, used)
    used.reset()
    repeated = process_hops(prefix, used)
    baseline = process_hops(prefix, fresh)
    assert len(repeated) == len(baseline)
    for left, right in zip(repeated, baseline, strict=True):
        np.testing.assert_array_equal(left, right)


def test_stationary_mixture_beats_passthrough_by_1_db() -> None:
    clean, mixture = _stationary_mixture(20261130, 0.1)
    passthrough = _aligned_slice(
        clean,
        render(mixture, StreamProcessor()),
        8320,
        320,
    )
    wiener = _aligned_slice(
        clean,
        render(mixture, StreamProcessor(gain=DecisionDirectedWiener())),
        8320,
        320,
    )
    passthrough_db = si_sdr_db(*passthrough)
    wiener_db = si_sdr_db(*wiener)
    delta_db = wiener_db - passthrough_db
    print(f"mixture_si_sdr_delta_db={delta_db:.6f}")
    assert delta_db >= 1.0


def test_clean_preservation_si_sdr_is_at_least_20_db() -> None:
    clean, mixture = _stationary_mixture(20261131, 1e-4)
    reference, estimate = _aligned_slice(
        clean,
        render(mixture, StreamProcessor(gain=DecisionDirectedWiener())),
        8320,
        320,
    )
    score_db = si_sdr_db(reference, estimate)
    print(f"clean_si_sdr_db={score_db:.6f}")
    assert score_db >= 20.0


def test_noise_only_rms_drops_by_at_least_6_db() -> None:
    rng = np.random.default_rng(20261132)
    noise = rng.standard_normal(32000).astype(np.float64) * 0.1
    passthrough = render(noise, StreamProcessor())
    suppressed = render(noise, StreamProcessor(gain=DecisionDirectedWiener()))
    _, passed = _aligned_slice(noise, passthrough, 8000, 320)
    _, quiet = _aligned_slice(noise, suppressed, 8000, 320)
    passthrough_rms = float(np.sqrt(np.mean(passed**2)))
    wiener_rms = float(np.sqrt(np.mean(quiet**2)))
    print(f"noise_rms_ratio_db={20.0 * np.log10(wiener_rms / passthrough_rms):.6f}")
    assert wiener_rms <= passthrough_rms * 10.0 ** (-6.0 / 20.0)


def test_wiener_hop_budget() -> None:
    rng = np.random.default_rng(20261124)
    processor = StreamProcessor(gain=DecisionDirectedWiener())
    hop_count = 6000
    warmup = 10
    elapsed_s = np.empty(hop_count - warmup, dtype=np.float64)
    measured = 0
    for index in range(hop_count):
        block = rng.standard_normal(HOP_SAMPLES).astype(np.float64)
        started = time.perf_counter()
        processor.process_block(block)
        duration_s = time.perf_counter() - started
        if index >= warmup:
            elapsed_s[measured] = duration_s
            measured += 1
    p95_ms = float(np.percentile(elapsed_s, 95) * 1000.0)
    underruns = int(np.count_nonzero(elapsed_s >= 0.010))
    print(f"wiener_p95_ms={p95_ms:.6f}")
    assert underruns == 0
