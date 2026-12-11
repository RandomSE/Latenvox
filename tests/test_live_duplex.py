"""Duplex callback in process. Does not open a device."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from latenvox import HOP_SAMPLES, LiveLoop, StreamProcessor
from latenvox.nsnet2 import NsNet2
from latenvox.onnx_gain import ship_hop


class _CountingGain:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, spectrum: np.ndarray) -> np.ndarray:
        self.calls += 1
        return np.ones(spectrum.shape, dtype=np.float64)

    def reset(self) -> None:
        self.calls = 0


def test_bypass_matches_passthrough_and_skips_enhanced_gain() -> None:
    gain = _CountingGain()
    loop = LiveLoop(StreamProcessor(gain=gain), bypass=True)
    assert LiveLoop().bypass is False
    assert loop.bypass is True
    passthrough = StreamProcessor()
    rng = np.random.default_rng(20261201)
    hop = loop._hop
    assert hop.shape == (HOP_SAMPLES,)
    assert hop.dtype == np.float64
    for _index in range(8):
        source = rng.standard_normal(HOP_SAMPLES).astype(np.float32)
        indata = source.reshape(HOP_SAMPLES, 1)
        outdata = np.zeros((HOP_SAMPLES, 1), dtype=np.float32)
        loop._on_audio(indata, outdata, HOP_SAMPLES, None, None)
        expected = passthrough.process_block(np.array(source, dtype=np.float64))
        np.testing.assert_array_equal(outdata[:, 0], expected.astype(np.float32))
    assert gain.calls == 0
    assert loop._hop is hop
    audible = LiveLoop(StreamProcessor(gain=gain), bypass=False)
    assert audible.bypass is False
    indata = np.zeros((HOP_SAMPLES, 1), dtype=np.float32)
    outdata = np.zeros((HOP_SAMPLES, 1), dtype=np.float32)
    for _index in range(4):
        audible._on_audio(indata, outdata, HOP_SAMPLES, None, None)
    assert gain.calls > 0


def test_duplex_callback_stays_under_10_ms(tmp_path: pytest.TempPathFactory) -> None:
    torch.manual_seed(20261201)
    module = NsNet2().cpu().eval()
    assert (module.fc, module.gru, module.mid, module.bins) == (400, 400, 600, 161)
    shipped = ship_hop(module, tmp_path)
    loop = LiveLoop(StreamProcessor(gain=shipped))
    assert loop.bypass is False
    rng = np.random.default_rng(20261201)
    blocks = rng.standard_normal((18000, HOP_SAMPLES)).astype(np.float32)
    outdata = np.zeros((HOP_SAMPLES, 1), dtype=np.float32)
    elapsed_s = np.empty(18000, dtype=np.float64)
    for index in range(18000):
        indata = blocks[index].reshape(HOP_SAMPLES, 1)
        started = time.perf_counter()
        loop._on_audio(indata, outdata, HOP_SAMPLES, None, None)
        elapsed_s[index] = time.perf_counter() - started
    underruns = int(np.count_nonzero(elapsed_s >= 0.010))
    p95_ms = float(np.percentile(elapsed_s, 95) * 1000.0)
    label = "hit" if p95_ms < 2.0 else "miss"
    print(f"duplex_p95_ms={p95_ms:.6f}")
    print(f"duplex_target_2ms={label}")
    assert underruns == 0
    assert label == "hit"
