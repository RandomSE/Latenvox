"""Delay, causality, and the named latency constants."""

from __future__ import annotations

import numpy as np
import pytest

from latenvox import (
    ALIGNMENT_LAG_SAMPLES,
    DNS_ACCOUNTED_LATENCY_MS,
    DNS_LATENCY_CAP_MS,
    HOP_SAMPLES,
    LOOKAHEAD_SAMPLES,
    SAMPLE_RATE,
    SAMPLES_BEFORE_FIRST_CONTENT,
    WINDOW_SAMPLES,
    StreamProcessor,
)
from tests.support import process_hops, render


def _delay_lag(rendered: np.ndarray, source: np.ndarray) -> int:
    """Lag of rendered relative to source.

    Positive lag means rendered[n] lines up with source[n - lag].
    """
    correlation = np.correlate(rendered, source, mode="full")
    lags = np.arange(-len(source) + 1, len(rendered))
    return int(lags[int(np.argmax(correlation))])


def test_latency_constants_match_the_dns_sum() -> None:
    assert LOOKAHEAD_SAMPLES == 0
    assert ALIGNMENT_LAG_SAMPLES == 160
    assert SAMPLES_BEFORE_FIRST_CONTENT == 320
    assert WINDOW_SAMPLES == 320
    assert HOP_SAMPLES == 160
    assert SAMPLE_RATE == 16000
    assert DNS_LATENCY_CAP_MS == 40
    expected_ms = (
        (WINDOW_SAMPLES + HOP_SAMPLES + LOOKAHEAD_SAMPLES) / SAMPLE_RATE * 1000
    )
    assert DNS_ACCOUNTED_LATENCY_MS == expected_ms
    assert DNS_ACCOUNTED_LATENCY_MS == 30
    assert DNS_ACCOUNTED_LATENCY_MS <= DNS_LATENCY_CAP_MS


def test_impulses_share_the_alignment_lag() -> None:
    sample_count = HOP_SAMPLES * 64
    lags: list[int] = []
    for position in (4000, 9000):
        source = np.zeros(sample_count, dtype=np.float64)
        source[position] = 1.0
        lags.append(_delay_lag(render(source), source))
    assert lags[0] == lags[1] == ALIGNMENT_LAG_SAMPLES


def test_samples_before_first_content_are_zero() -> None:
    processor = StreamProcessor()
    first = np.full(HOP_SAMPLES, 0.25, dtype=np.float64)
    second = np.full(HOP_SAMPLES, -0.5, dtype=np.float64)
    priming = processor.process_block(first)
    assert priming.shape == (HOP_SAMPLES,)
    assert priming.dtype == np.float64
    assert np.all(priming == 0.0)
    first_content = processor.process_block(second)
    assert first_content.shape == (HOP_SAMPLES,)
    assert not np.all(first_content == 0.0)
    assert first_content[0] == 0.0
    np.testing.assert_allclose(first_content[1:], first[1:], atol=1e-8)


def test_future_hops_do_not_change_returned_blocks() -> None:
    hop_count = 24
    source = np.random.default_rng(7).standard_normal(hop_count * HOP_SAMPLES)
    source = source.astype(np.float64)
    for boundary_hops in (1, 2, 4, 9, 15):
        boundary = boundary_hops * HOP_SAMPLES
        altered = source.copy()
        altered[boundary:] = source[boundary:] + 1.0
        original_blocks = process_hops(source)
        altered_blocks = process_hops(altered)
        for index in range(boundary_hops):
            np.testing.assert_array_equal(original_blocks[index], altered_blocks[index])
        changed = any(
            not np.array_equal(original_blocks[index], altered_blocks[index])
            for index in range(boundary_hops, hop_count)
        )
        assert changed


def test_reset_clears_priming() -> None:
    processor = StreamProcessor()
    block = np.ones(HOP_SAMPLES, dtype=np.float64)
    processor.process_block(block)
    processor.process_block(block)
    processor.reset()
    priming = processor.process_block(block)
    assert np.all(priming == 0.0)


def test_process_block_reuses_its_output_array() -> None:
    """The hot-path hop is one array. Keeping it means copying it."""
    processor = StreamProcessor()
    block = np.ones(HOP_SAMPLES, dtype=np.float64)
    priming = processor.process_block(block.copy())
    first = processor.process_block(block.copy())
    second = processor.process_block(block.copy())
    assert priming is not first
    assert first is second
    second[0] = 3.0
    assert first[0] == 3.0


def test_process_block_rejects_wrong_shape_and_dtype() -> None:
    processor = StreamProcessor()
    with pytest.raises(ValueError):
        processor.process_block(np.zeros(HOP_SAMPLES - 1, dtype=np.float64))
    with pytest.raises(ValueError):
        processor.process_block(np.zeros((HOP_SAMPLES, 1), dtype=np.float64))
    with pytest.raises(ValueError):
        processor.process_block(np.zeros(HOP_SAMPLES, dtype=np.float32))
