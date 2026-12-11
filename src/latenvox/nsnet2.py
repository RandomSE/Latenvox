"""Causal NSNet2 gain, matched to the phase 1 sqrt-Hann stream."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from latenvox.config import (
    ALIGNMENT_LAG_SAMPLES,
    HOP_SAMPLES,
    SAMPLES_BEFORE_FIRST_CONTENT,
    WINDOW_SAMPLES,
)

_BINS = WINDOW_SAMPLES // 2 + 1


def _sqrt_hann(length: int) -> np.ndarray:
    bins = np.arange(length, dtype=np.float64)
    return np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * bins / length))


_WINDOW = _sqrt_hann(WINDOW_SAMPLES)
_HANN = _WINDOW * _WINDOW


def _torch_window(reference: torch.Tensor) -> torch.Tensor:
    bins = torch.arange(WINDOW_SAMPLES, device=reference.device, dtype=reference.dtype)
    return torch.sqrt(0.5 - 0.5 * torch.cos(2.0 * torch.pi * bins / WINDOW_SAMPLES))


class NsNet2(nn.Module):
    """FC-GRU-GRU-FC-FC-FC mask. Two separate one-layer GRUs."""

    def __init__(
        self,
        fc: int = 400,
        gru: int = 400,
        mid: int = 600,
        bins: int = _BINS,
    ) -> None:
        super().__init__()
        self.fc = fc
        self.gru = gru
        self.mid = mid
        self.bins = bins
        self.input_fc = nn.Linear(bins, fc)
        self.gru1 = nn.GRU(fc, gru, num_layers=1, batch_first=True, bidirectional=False)
        self.gru2 = nn.GRU(gru, gru, num_layers=1, batch_first=True, bidirectional=False)
        self.mid1 = nn.Linear(gru, mid)
        self.mid2 = nn.Linear(mid, mid)
        self.out = nn.Linear(mid, bins)

    def step(
        self,
        frame: torch.Tensor,
        h1: torch.Tensor,
        h2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map one frame and two GRU states to a sigmoid gain and the next states."""
        single = frame.dim() == 1
        if single:
            frame = frame.unsqueeze(0)
        hidden = torch.relu(self.input_fc(frame)).unsqueeze(1)
        y1, next_h1 = self.gru1(hidden, h1)
        y2, next_h2 = self.gru2(y1, h2)
        features = torch.relu(self.mid1(y2.squeeze(1)))
        features = torch.relu(self.mid2(features))
        gain = torch.sigmoid(self.out(features))
        if single:
            gain = gain.squeeze(0)
        return gain, next_h1, next_h2

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Sigmoid gains for a sequence. The initial GRU state is zeros.

        ``frames`` is ``(time, bins)`` or ``(batch, time, bins)``.
        """
        single = frames.dim() == 2
        if single:
            frames = frames.unsqueeze(0)
        hidden = torch.relu(self.input_fc(frames))
        y1, _state1 = self.gru1(hidden)
        y2, _state2 = self.gru2(y1)
        features = torch.relu(self.mid1(y2))
        features = torch.relu(self.mid2(features))
        gain = torch.sigmoid(self.out(features))
        if single:
            gain = gain.squeeze(0)
        return gain


class NsNet2Gain:
    """StreamProcessor gain. Eval mode, CPU, two carried GRU states."""

    def __init__(self, module: NsNet2 | None = None) -> None:
        self.module = NsNet2() if module is None else module
        self.module.cpu()
        self.module.eval()
        self._h1 = torch.zeros(1, 1, self.module.gru)
        self._h2 = torch.zeros(1, 1, self.module.gru)

    def reset(self) -> None:
        """Zero both hidden states."""
        self._h1 = torch.zeros(1, 1, self.module.gru)
        self._h2 = torch.zeros(1, 1, self.module.gru)

    def __call__(self, spectrum: np.ndarray) -> np.ndarray:
        """Return a float64 gain of shape (161,) for this complex frame."""
        power = np.maximum(np.abs(spectrum) ** 2, 1e-12)
        feature = torch.from_numpy(np.log10(power).astype(np.float32))
        with torch.no_grad():
            gain, self._h1, self._h2 = self.module.step(feature, self._h1, self._h2)
        return gain.detach().cpu().numpy().astype(np.float64)


def analyze_frames(waveform: np.ndarray) -> np.ndarray:
    """Complex frames the streaming spy sees. The first exists after 320 samples."""
    samples = np.asarray(waveform, dtype=np.float64)
    if samples.ndim != 1 or len(samples) % HOP_SAMPLES != 0:
        raise ValueError("waveform must be 1-d and a multiple of the hop")
    hop_count = len(samples) // HOP_SAMPLES
    if hop_count < 2:
        return np.zeros((0, _BINS), dtype=np.complex128)
    frames = [
        np.fft.rfft(samples[index * HOP_SAMPLES : index * HOP_SAMPLES + WINDOW_SAMPLES] * _WINDOW)
        for index in range(hop_count - 1)
    ]
    return np.stack(frames)


def synthesize(spectra: np.ndarray) -> np.ndarray:
    """Overlap-add complex frames with the phase 1 window and first-hop scale."""
    frames = np.asarray(spectra)
    if frames.ndim != 2 or frames.shape[1] != _BINS:
        raise ValueError(f"spectra must have shape (frames, {_BINS})")
    hop_count = frames.shape[0] + 1
    output = np.zeros(hop_count * HOP_SAMPLES, dtype=np.float64)
    accumulator = np.zeros(WINDOW_SAMPLES, dtype=np.float64)
    scaled = False
    for index in range(frames.shape[0]):
        accumulator += np.fft.irfft(frames[index], n=WINDOW_SAMPLES) * _WINDOW
        hop = accumulator[:HOP_SAMPLES].copy()
        if not scaled:
            hop[0] = 0.0
            hop[1:] /= _HANN[1:HOP_SAMPLES]
            scaled = True
        accumulator[:HOP_SAMPLES] = accumulator[HOP_SAMPLES:]
        accumulator[HOP_SAMPLES:] = 0.0
        start = (index + 1) * HOP_SAMPLES
        output[start : start + HOP_SAMPLES] = hop
    return output


def _analyze_torch(waveform: torch.Tensor) -> torch.Tensor:
    window = _torch_window(waveform)
    hop_count = int(waveform.shape[0] // HOP_SAMPLES)
    frames = [
        torch.fft.rfft(waveform[index * HOP_SAMPLES : index * HOP_SAMPLES + WINDOW_SAMPLES] * window)
        for index in range(hop_count - 1)
    ]
    return torch.stack(frames)


def _synthesize_torch(spectra: torch.Tensor) -> torch.Tensor:
    window = _torch_window(spectra.real)
    hann = window * window
    hops = [spectra.new_zeros(HOP_SAMPLES, dtype=window.dtype)]
    accumulator = spectra.new_zeros(WINDOW_SAMPLES, dtype=window.dtype)
    scaled = False
    for index in range(spectra.shape[0]):
        accumulator = accumulator + torch.fft.irfft(spectra[index], n=WINDOW_SAMPLES) * window
        hop = accumulator[:HOP_SAMPLES]
        if not scaled:
            head = hop.clone()
            head = torch.cat((head.new_zeros(1), head[1:] / hann[1:HOP_SAMPLES]))
            hop = head
            scaled = True
        else:
            hop = hop.clone()
        accumulator = torch.cat((accumulator[HOP_SAMPLES:], accumulator.new_zeros(HOP_SAMPLES)))
        hops.append(hop)
    return torch.cat(hops)


def _log_power(spectra: torch.Tensor) -> torch.Tensor:
    return torch.log10(torch.clamp(spectra.abs() ** 2, min=1e-12))


def enhancement_loss(
    model: NsNet2,
    noisy: np.ndarray,
    clean: np.ndarray,
) -> torch.Tensor:
    """Consistency plus time L1 for one crop. The GRU starts at zero."""
    device = next(model.parameters()).device
    noisy_t = torch.as_tensor(noisy, dtype=torch.float32, device=device)
    clean_t = torch.as_tensor(clean, dtype=torch.float32, device=device)
    noisy_spec = _analyze_torch(noisy_t)
    gain = model.forward(_log_power(noisy_spec))
    estimate = _synthesize_torch(noisy_spec * gain.to(noisy_spec.dtype))
    aligned = estimate[ALIGNMENT_LAG_SAMPLES:]
    stop = int(clean_t.shape[0] - SAMPLES_BEFORE_FIRST_CONTENT)
    time_l1 = torch.mean(
        torch.abs(
            aligned[SAMPLES_BEFORE_FIRST_CONTENT:stop]
            - clean_t[SAMPLES_BEFORE_FIRST_CONTENT:stop]
        )
    )
    estimate_spec = _analyze_torch(estimate)
    clean_spec = _analyze_torch(clean_t)
    shared = min(int(estimate_spec.shape[0]), int(clean_spec.shape[0]))
    consistency = torch.mean(
        (_log_power(estimate_spec[:shared]) - _log_power(clean_spec[:shared]).detach()) ** 2
    )
    return consistency + time_l1
