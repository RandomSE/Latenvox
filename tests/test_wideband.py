"""48 kHz bridge into the 16 kHz stream. The 16 kHz contract stays put."""

from __future__ import annotations

import numpy as np
import pytest

from latenvox.config import HOP_SAMPLES, SAMPLE_RATE, WIDE_HOP_SAMPLES, WIDE_SAMPLE_RATE
from latenvox.wideband import WidebandProcessor


def test_wideband_rates_keep_the_narrow_contract() -> None:
    assert SAMPLE_RATE == 16_000
    assert HOP_SAMPLES == 160
    assert WIDE_SAMPLE_RATE == 48_000
    assert WIDE_HOP_SAMPLES == 480
    assert WIDE_SAMPLE_RATE // SAMPLE_RATE == 3
    assert WIDE_HOP_SAMPLES // HOP_SAMPLES == 3


class _Recorder:
    def __init__(self) -> None:
        self.blocks: list[np.ndarray] = []

    def process_block(self, block: np.ndarray) -> np.ndarray:
        self.blocks.append(np.array(block, dtype=np.float64, copy=True))
        return np.array(block, dtype=np.float64, copy=True)

    def reset(self) -> None:
        self.blocks.clear()


def test_wideband_rejects_a_narrow_block() -> None:
    processor = WidebandProcessor()
    with pytest.raises(ValueError):
        processor.process_block(np.ones(HOP_SAMPLES, dtype=np.float64))
    with pytest.raises(ValueError):
        processor.process_block(np.ones(WIDE_HOP_SAMPLES, dtype=np.float32))


def test_wideband_sends_narrow_hops_and_holds_dc() -> None:
    recorder = _Recorder()
    processor = WidebandProcessor(recorder)
    block = np.ones(WIDE_HOP_SAMPLES, dtype=np.float64)
    rendered = [processor.process_block(block.copy()) for _index in range(24)]
    assert recorder.blocks
    assert all(hop.shape == (HOP_SAMPLES,) and hop.dtype == np.float64 for hop in recorder.blocks)
    assert rendered[-1].shape == (WIDE_HOP_SAMPLES,)
    assert rendered[-1].dtype == np.float64
    tail = np.concatenate(rendered[-4:])
    assert abs(float(np.mean(tail)) - 1.0) < 0.05


def test_wideband_upsample_rejects_images() -> None:
    """A 2 kHz narrow tone must not keep a sample-hold image above 8 kHz."""

    class _Tone:
        def __init__(self) -> None:
            self.index = 0

        def process_block(self, block: np.ndarray) -> np.ndarray:
            del block
            positions = np.arange(HOP_SAMPLES) + self.index
            self.index += HOP_SAMPLES
            return np.sin(2.0 * np.pi * 2000.0 * positions / SAMPLE_RATE)

    processor = WidebandProcessor(_Tone())
    silence = np.zeros(WIDE_HOP_SAMPLES, dtype=np.float64)
    rendered = [processor.process_block(silence.copy()) for _index in range(16)]
    tail = np.concatenate(rendered[-4:])
    spectrum = np.fft.rfft(tail)
    freqs = np.fft.rfftfreq(tail.shape[0], d=1.0 / WIDE_SAMPLE_RATE)
    power = np.abs(spectrum) ** 2
    base = float(power[freqs < 8_000.0].sum())
    image = float(power[freqs >= 8_000.0].sum())
    assert base > 0.0
    assert image / base < 0.01


def test_wideband_is_causal() -> None:
    rng = np.random.default_rng(20261201)
    hops = [rng.standard_normal(WIDE_HOP_SAMPLES) for _index in range(6)]
    altered = [hop.copy() for hop in hops]
    altered[4] += 1.0
    left = WidebandProcessor()
    right = WidebandProcessor()
    for index in range(4):
        np.testing.assert_array_equal(
            left.process_block(hops[index]),
            right.process_block(altered[index]),
        )
