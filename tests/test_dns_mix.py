"""DNS mixer math and the held-out manifest. Does not train."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from latenvox import SAMPLE_RATE
from latenvox.data import read_mono_wav
from latenvox.dns_mix import build_manifest, choose_holdout_family, mix_at_snr


def _snr_db(clean: np.ndarray, mixed: np.ndarray) -> float:
    residual = mixed - clean
    clean_power = float(np.mean(clean**2))
    noise_power = float(np.mean(residual**2))
    return 10.0 * np.log10(clean_power / noise_power)


def test_mix_at_snr_hits_requested_level() -> None:
    rng = np.random.default_rng(20261201)
    sample_count = 16000
    time_s = np.arange(sample_count, dtype=np.float64) / sample_count
    clean = np.sin(2.0 * np.pi * time_s)
    noise = rng.standard_normal(sample_count)
    for snr_db in (0, 5, 10, 15, -5):
        mixed = mix_at_snr(clean, noise, snr_db, rng)
        assert mixed.shape == clean.shape
        assert mixed.dtype == np.float64
        assert abs(_snr_db(clean, mixed) - snr_db) < 0.1


def test_mix_at_snr_tiles_and_crops() -> None:
    rng = np.random.default_rng(20261201)
    clean = np.sin(np.linspace(0.0, 20.0, 8000, dtype=np.float64))
    short = rng.standard_normal(500)
    long = rng.standard_normal(20000)
    for noise in (short, long):
        mixed = mix_at_snr(clean, noise, 10.0, rng)
        assert mixed.shape == clean.shape
        assert abs(_snr_db(clean, mixed) - 10.0) < 0.1


def test_mix_at_snr_rejects_silence() -> None:
    rng = np.random.default_rng(1)
    tone = np.ones(128, dtype=np.float64)
    with pytest.raises(ValueError):
        mix_at_snr(np.zeros(128, dtype=np.float64), tone, 0.0, rng)
    with pytest.raises(ValueError):
        mix_at_snr(tone, np.zeros(32, dtype=np.float64), 5.0, rng)


def test_holdout_defaults_to_the_last_alphabetical_name() -> None:
    assert choose_holdout_family(["cafe", "street"], None) == "street"
    assert choose_holdout_family(["baker", "cafe"], None) == "cafe"
    assert choose_holdout_family(["baker", "cafe"], "baker") == "baker"
    with pytest.raises(ValueError):
        choose_holdout_family(["cafe", "street"], "subway")


def _write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def test_manifest_holds_out_street_and_minus_5_db(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    noise_dir = tmp_path / "noise"
    output_dir = tmp_path / "out"
    tone = np.sin(np.linspace(0.0, 80.0, 3200, dtype=np.float64))
    _write_wav(clean_dir / "p226_a.wav", tone)
    _write_wav(clean_dir / "p100_b.wav", tone * 0.5)
    _write_wav(clean_dir / "p232_skip.wav", tone)
    _write_wav(clean_dir / "p257_skip.wav", tone)
    cafe = np.random.default_rng(1).standard_normal(4000)
    street = np.random.default_rng(2).standard_normal(4000)
    _write_wav(noise_dir / "cafe" / "room.wav", cafe)
    _write_wav(noise_dir / "street" / "road.wav", street)
    manifest = build_manifest(
        clean_dir,
        noise_dir,
        output_dir,
        holdout_family="street",
    )
    assert manifest.holdout_family == "street"
    assert manifest.train
    assert len(manifest.train) <= 720
    for clip in manifest.train:
        assert clip.family == "cafe"
        assert clip.snr_db in (0, 5, 10, 15)
        assert clip.snr_db != -5
        assert "p232" not in clip.source_name
        assert "p257" not in clip.source_name
        assert "train" in clip.noisy_path.parts
    assert len(manifest.val) == 8
    for clip in manifest.val:
        assert clip.family == "cafe"
        assert clip.snr_db == 5
        assert "val" in clip.noisy_path.parts
    street_clips = [clip for clip in manifest.holdout if clip.family == "street"]
    low_snr = [clip for clip in manifest.holdout if clip.snr_db == -5]
    assert len(street_clips) == 20
    assert all(clip.snr_db == 5 for clip in street_clips)
    assert len(low_snr) == 20
    assert all(clip.family == "cafe" for clip in low_snr)
    assert all("holdout" in clip.noisy_path.parts for clip in manifest.holdout)
    noisy, clean = read_mono_wav(manifest.train[0].noisy_path), read_mono_wav(
        manifest.train[0].clean_path
    )
    assert len(noisy) == SAMPLE_RATE * 4
    assert len(clean) == SAMPLE_RATE * 4
