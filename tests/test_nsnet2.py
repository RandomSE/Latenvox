"""Causal NSNet2 graph, stream parity, and a toy loss drop. No corpus train."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from latenvox import (
    ALIGNMENT_LAG_SAMPLES,
    HOP_SAMPLES,
    SAMPLE_RATE,
    SAMPLES_BEFORE_FIRST_CONTENT,
    WINDOW_SAMPLES,
    StreamProcessor,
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


class _SpyGain:
    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []

    def __call__(self, spectrum: np.ndarray) -> np.ndarray:
        self.frames.append(np.array(spectrum, dtype=np.complex128, copy=True))
        return np.ones(spectrum.shape, dtype=np.float64)

    def reset(self) -> None:
        self.frames.clear()


def test_import_latenvox_does_not_import_torch() -> None:
    code = "import latenvox, sys; raise SystemExit(0 if 'torch' not in sys.modules else 1)"
    completed = subprocess.run([sys.executable, "-c", code], check=False)
    assert completed.returncode == 0


def test_published_step_shape_and_range() -> None:
    torch = pytest.importorskip("torch")
    from latenvox.nsnet2 import NsNet2

    torch.manual_seed(0)
    model = NsNet2()
    grus = [module for module in model.modules() if isinstance(module, torch.nn.GRU)]
    linears = [module for module in model.modules() if isinstance(module, torch.nn.Linear)]
    assert len(grus) == 2
    assert all(gru.hidden_size == 400 and not gru.bidirectional for gru in grus)
    assert linears[-1].out_features == 161
    frame = torch.randn(161)
    hidden = torch.zeros(1, 1, 400)
    gain, next_h1, next_h2 = model.step(frame, hidden, hidden.clone())
    assert gain.shape == (161,)
    assert torch.all(gain > 0.0)
    assert torch.all(gain < 1.0)
    assert next_h1.shape == hidden.shape
    assert next_h2.shape == hidden.shape


def test_sequence_forward_matches_step_loop() -> None:
    torch = pytest.importorskip("torch")
    from latenvox.nsnet2 import NsNet2

    torch.manual_seed(1)
    model = NsNet2()
    model.eval()
    frames = torch.randn(8, 161)
    hidden_1 = torch.zeros(1, 1, 400)
    hidden_2 = torch.zeros(1, 1, 400)
    stepped = []
    with torch.no_grad():
        for index in range(frames.shape[0]):
            gain, hidden_1, hidden_2 = model.step(frames[index], hidden_1, hidden_2)
            stepped.append(gain)
        looped = torch.stack(stepped)
        sequenced = model.forward(frames)
    assert torch.max(torch.abs(looped - sequenced)).item() < 1e-5


def test_analyze_frames_match_stream_spy_and_ones_gain_snr() -> None:
    pytest.importorskip("torch")
    from latenvox.nsnet2 import analyze_frames, synthesize

    sample_count = SAMPLE_RATE * 2
    source = _tone(1000.0, sample_count)
    assert 1000 / SAMPLE_RATE * WINDOW_SAMPLES == 20
    spy = _SpyGain()
    render(source, StreamProcessor(gain=spy))
    analyzed = analyze_frames(source)
    observed = np.stack(spy.frames)
    assert observed.shape == analyzed.shape
    assert np.max(np.abs(observed - analyzed)) < 1e-8
    rendered = synthesize(analyzed)
    assert rendered.shape == source.shape
    assert rendered.dtype == np.float64
    assert _snr_db(source, rendered) > 60.0


def test_nsnet2_gain_is_causal_and_reset_clears_state() -> None:
    torch = pytest.importorskip("torch")
    from latenvox.nsnet2 import NsNet2, NsNet2Gain

    torch.manual_seed(2)
    template = NsNet2()
    weights = {key: value.detach().clone() for key, value in template.state_dict().items()}

    def processor() -> tuple[StreamProcessor, NsNet2Gain]:
        model = NsNet2()
        model.load_state_dict(weights)
        gain = NsNet2Gain(model)
        return StreamProcessor(gain=gain), gain

    hop_count = 24
    source = np.random.default_rng(7).standard_normal(hop_count * HOP_SAMPLES)
    source = source.astype(np.float64)
    for boundary_hops in (1, 2, 4, 9, 15):
        boundary = boundary_hops * HOP_SAMPLES
        altered = source.copy()
        altered[boundary:] = source[boundary:] + 1.0
        original, _gain_a = processor()
        changed, _gain_b = processor()
        original_blocks = process_hops(source, original)
        altered_blocks = process_hops(altered, changed)
        for index in range(boundary_hops):
            np.testing.assert_array_equal(original_blocks[index], altered_blocks[index])
        diverged = any(
            not np.array_equal(original_blocks[index], altered_blocks[index])
            for index in range(boundary_hops, hop_count)
        )
        assert diverged

    rng = np.random.default_rng(11)
    warmup = rng.standard_normal(30 * HOP_SAMPLES).astype(np.float64)
    prefix = rng.standard_normal(20 * HOP_SAMPLES).astype(np.float64)
    used, used_gain = processor()
    fresh, _fresh_gain = processor()
    process_hops(warmup, used)
    used.reset()
    used_gain.reset()
    repeated = process_hops(prefix, used)
    baseline = process_hops(prefix, fresh)
    for left, right in zip(repeated, baseline, strict=True):
        np.testing.assert_array_equal(left, right)


def test_toy_width_loss_falls() -> None:
    torch = pytest.importorskip("torch")
    from latenvox.nsnet2 import NsNet2, enhancement_loss

    torch.manual_seed(0)
    model = NsNet2(fc=16, gru=16, mid=16)
    sample_count = 3200
    time_s = np.arange(sample_count, dtype=np.float64) / SAMPLE_RATE
    clean = 0.2 * (
        np.sin(2.0 * np.pi * 220.0 * time_s)
        + np.sin(2.0 * np.pi * 660.0 * time_s)
        + np.sin(2.0 * np.pi * 1400.0 * time_s)
    )
    rng = np.random.default_rng(20261130)
    noisy = [clean + rng.standard_normal(sample_count) * 0.1 for _ in range(8)]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses: list[float] = []
    cursor = 0
    for _step in range(40):
        optimizer.zero_grad()
        total = enhancement_loss(model, noisy[cursor % 8], clean)
        cursor += 1
        total = total + enhancement_loss(model, noisy[cursor % 8], clean)
        cursor += 1
        loss = total / 2.0
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    first = float(np.mean(losses[:5]))
    last = float(np.mean(losses[-5:]))
    print(f"toy_loss_first={first:.6f}")
    print(f"toy_loss_last={last:.6f}")
    assert np.isfinite(first)
    assert np.isfinite(last)
    assert last < first


def test_published_net_hop_budget() -> None:
    pytest.importorskip("torch")
    from latenvox.nsnet2 import NsNet2, NsNet2Gain

    rng = np.random.default_rng(20261124)
    processor = StreamProcessor(gain=NsNet2Gain(NsNet2()))
    hop_count = 200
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
    print(f"nsnet2_p95_ms={p95_ms:.6f}")
    assert underruns == 0
