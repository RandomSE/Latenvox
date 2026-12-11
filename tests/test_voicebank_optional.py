"""Optional local VoiceBank record. Skips unless both directories are set."""

from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np
import pytest

from latenvox import (
    ALIGNMENT_LAG_SAMPLES,
    HOP_SAMPLES,
    SAMPLE_RATE,
    SAMPLES_BEFORE_FIRST_CONTENT,
    DecisionDirectedWiener,
    StreamProcessor,
    si_sdr_db,
)
from latenvox.metrics import dnsmos_means
from tests.support import render


def _read_mono_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getframerate() != SAMPLE_RATE:
            raise ValueError(f"{path} must be mono {SAMPLE_RATE} Hz")
        if handle.getsampwidth() != 2:
            raise ValueError(f"{path} must be 16-bit PCM")
        frames = handle.readframes(handle.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0


def _matched_pairs(noisy_dir: Path, clean_dir: Path) -> list[tuple[Path, Path]]:
    clean_by_name = {path.name: path for path in clean_dir.glob("*.wav")}
    pairs: list[tuple[Path, Path]] = []
    for noisy in sorted(noisy_dir.glob("*.wav")):
        clean = clean_by_name.get(noisy.name)
        if clean is not None:
            pairs.append((noisy, clean))
    return pairs


def _hop_aligned(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    limit = min(len(left), len(right))
    limit -= limit % HOP_SAMPLES
    if limit <= 0:
        raise ValueError("pair is shorter than one hop")
    return left[:limit].copy(), right[:limit].copy()


def _scored_pair(
    clean: np.ndarray,
    rendered: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    aligned = rendered[ALIGNMENT_LAG_SAMPLES:]
    length = min(len(clean), len(aligned))
    edge = SAMPLES_BEFORE_FIRST_CONTENT
    if length <= 2 * edge:
        return clean[:length], aligned[:length]
    return clean[edge : length - edge], aligned[edge : length - edge]


@pytest.mark.skipif(
    not os.environ.get("VOICEBANK_NOISY") or not os.environ.get("VOICEBANK_CLEAN"),
    reason="VOICEBANK_NOISY and VOICEBANK_CLEAN are not set",
)
def test_local_voicebank_record() -> None:
    noisy_dir = Path(os.environ["VOICEBANK_NOISY"])
    clean_dir = Path(os.environ["VOICEBANK_CLEAN"])
    pairs = _matched_pairs(noisy_dir, clean_dir)
    assert pairs
    passthrough_scores: list[float] = []
    wiener_scores: list[float] = []
    passthrough_clips: list[np.ndarray] = []
    wiener_clips: list[np.ndarray] = []
    clean_clips: list[np.ndarray] = []
    for noisy_path, clean_path in pairs:
        noisy, clean = _hop_aligned(_read_mono_wav(noisy_path), _read_mono_wav(clean_path))
        clean_ref, passthrough = _scored_pair(clean, render(noisy, StreamProcessor()))
        _, enhanced = _scored_pair(
            clean,
            render(noisy, StreamProcessor(gain=DecisionDirectedWiener())),
        )
        passthrough_scores.append(si_sdr_db(clean_ref, passthrough))
        wiener_scores.append(si_sdr_db(clean_ref, enhanced))
        clean_clips.append(clean_ref)
        passthrough_clips.append(passthrough)
        wiener_clips.append(enhanced)
    passthrough_mean = float(np.mean(passthrough_scores))
    wiener_mean = float(np.mean(wiener_scores))
    print(f"voicebank_si_sdr_passthrough_db={passthrough_mean:.6f}")
    print(f"voicebank_si_sdr_wiener_db={wiener_mean:.6f}")
    print(f"voicebank_si_sdr_delta_db={wiener_mean - passthrough_mean:.6f}")
    assert np.isfinite(passthrough_mean)
    assert np.isfinite(wiener_mean)
    try:
        from pystoi import stoi
    except ImportError:
        stoi = None
    if stoi is not None:
        passthrough_stoi = [
            float(stoi(clean, estimate, SAMPLE_RATE, extended=False))
            for clean, estimate in zip(clean_clips, passthrough_clips, strict=True)
        ]
        wiener_stoi = [
            float(stoi(clean, estimate, SAMPLE_RATE, extended=False))
            for clean, estimate in zip(clean_clips, wiener_clips, strict=True)
        ]
        print(f"voicebank_stoi_passthrough={float(np.mean(passthrough_stoi)):.6f}")
        print(f"voicebank_stoi_wiener={float(np.mean(wiener_stoi)):.6f}")
    model_path = os.environ.get("DNSMOS_ONNX")
    if not model_path:
        return
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return
    passed_sig, passed_bak, passed_ovrl = dnsmos_means(passthrough_clips, model_path)
    wiener_sig, wiener_bak, wiener_ovrl = dnsmos_means(wiener_clips, model_path)
    print(f"voicebank_dnsmos_passthrough_sig={passed_sig:.6f}")
    print(f"voicebank_dnsmos_passthrough_bak={passed_bak:.6f}")
    print(f"voicebank_dnsmos_passthrough_ovrl={passed_ovrl:.6f}")
    print(f"voicebank_dnsmos_wiener_sig={wiener_sig:.6f}")
    print(f"voicebank_dnsmos_wiener_bak={wiener_bak:.6f}")
    print(f"voicebank_dnsmos_wiener_ovrl={wiener_ovrl:.6f}")
