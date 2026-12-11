"""VoiceBank wav pairs and the p226 / p232 / p257 speaker split."""

from __future__ import annotations

import re
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from latenvox.config import SAMPLE_RATE

_SPEAKER = re.compile(r"p\d+")
VALIDATION_SPEAKER = "p226"
TEST_SPEAKERS = frozenset({"p232", "p257"})


@dataclass(frozen=True)
class WavPair:
    """One noisy/clean filename with a parsed speaker id."""

    speaker: str
    name: str
    noisy_path: Path
    clean_path: Path

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        return read_mono_wav(self.noisy_path), read_mono_wav(self.clean_path)


def read_mono_wav(path: Path) -> np.ndarray:
    """Read one 16-bit mono 16 kHz wav into float64."""
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getframerate() != SAMPLE_RATE:
            raise ValueError(f"{path} must be mono {SAMPLE_RATE} Hz")
        if handle.getsampwidth() != 2:
            raise ValueError(f"{path} must be 16-bit PCM")
        frames = handle.readframes(handle.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0


def speaker_id(filename: str) -> str | None:
    """Return the ``p`` + digits token before the first underscore."""
    token = Path(filename).name.split("_", 1)[0]
    if _SPEAKER.fullmatch(token):
        return token
    return None


def load_pairs(noisy_dir: Path, clean_dir: Path) -> tuple[list[WavPair], int]:
    """Match wav names. Return pairs and the count of names without a speaker id."""
    clean_by_name = {path.name: path for path in clean_dir.glob("*.wav")}
    pairs: list[WavPair] = []
    skipped = 0
    for noisy in sorted(noisy_dir.glob("*.wav")):
        speaker = speaker_id(noisy.name)
        clean = clean_by_name.get(noisy.name)
        if speaker is None or clean is None:
            skipped += 1
            continue
        pairs.append(WavPair(speaker, noisy.name, noisy, clean))
    return pairs, skipped


def split_by_speaker(
    pairs: list[WavPair],
) -> tuple[list[WavPair], list[WavPair], list[WavPair]]:
    """Train, validation (p226), and test (p232 and p257)."""
    train: list[WavPair] = []
    validation: list[WavPair] = []
    test: list[WavPair] = []
    for pair in pairs:
        if pair.speaker == VALIDATION_SPEAKER:
            validation.append(pair)
        elif pair.speaker in TEST_SPEAKERS:
            test.append(pair)
        else:
            train.append(pair)
    return train, validation, test
