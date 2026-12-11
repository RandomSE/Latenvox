"""Offline NsNet2.forward versus the streaming step loop. Always on."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from latenvox import HOP_SAMPLES, SAMPLE_RATE, StreamProcessor
from latenvox.nsnet2 import NsNet2, NsNet2Gain, analyze_frames, synthesize
from tests.support import render


def _log_power(spectra: np.ndarray) -> np.ndarray:
    power = np.maximum(np.abs(spectra) ** 2, 1e-12)
    return np.log10(power)


@pytest.fixture(scope="module")
def ten_second_waveforms() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Float32 views of offline, stepped, and StreamProcessor waveforms."""
    torch.manual_seed(20261201)
    module = NsNet2().cpu().eval()
    assert (module.fc, module.gru, module.mid, module.bins) == (400, 400, 600, 161)
    assert next(module.parameters()).device.type == "cpu"
    waveform = (
        np.random.default_rng(20261201).standard_normal(SAMPLE_RATE * 10) * 0.1
    ).astype(np.float64)
    assert len(waveform) % HOP_SAMPLES == 0
    spectra = analyze_frames(waveform)
    features = torch.from_numpy(_log_power(spectra).astype(np.float32))
    with torch.no_grad():
        offline_gain = module.forward(features)
        hidden_1 = torch.zeros(1, 1, module.gru)
        hidden_2 = torch.zeros(1, 1, module.gru)
        stepped = []
        for index in range(features.shape[0]):
            gain, hidden_1, hidden_2 = module.step(features[index], hidden_1, hidden_2)
            stepped.append(gain)
        stepped_gain = torch.stack(stepped)
    offline_wave = synthesize(spectra * offline_gain.detach().cpu().numpy())
    stepped_wave = synthesize(spectra * stepped_gain.detach().cpu().numpy())
    assert offline_wave.dtype == np.float64
    assert stepped_wave.dtype == np.float64
    processed = render(waveform, StreamProcessor(gain=NsNet2Gain(module)))
    assert processed.dtype == np.float64
    return (
        offline_wave.astype(np.float32),
        stepped_wave.astype(np.float32),
        processed.astype(np.float32),
    )


def test_offline_forward_matches_streaming_step(
    ten_second_waveforms: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    offline, stepped, _processed = ten_second_waveforms
    assert offline.shape == stepped.shape
    assert float(np.max(np.abs(offline - stepped))) < 1e-4


def test_stream_processor_matches_streaming_synthesize(
    ten_second_waveforms: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    _offline, stepped, processed = ten_second_waveforms
    assert processed.shape == stepped.shape
    overlap = slice(HOP_SAMPLES, None)
    assert float(np.max(np.abs(processed[overlap] - stepped[overlap]))) < 1e-4
