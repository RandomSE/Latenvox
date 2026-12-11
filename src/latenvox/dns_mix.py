"""Capped DNS mixes with one held-out noise family. Pytest does not train."""

from __future__ import annotations

import argparse
import os
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from latenvox.config import (
    ALIGNMENT_LAG_SAMPLES,
    HOP_SAMPLES,
    SAMPLE_RATE,
    SAMPLES_BEFORE_FIRST_CONTENT,
)
from latenvox.data import read_mono_wav, speaker_id

TRAIN_SNRS = (0, 5, 10, 15)
VAL_SNR = 5
VAL_COUNT = 8
HOLDOUT_SNR = 5
HOLDOUT_COUNT = 20
SEEN_LOW_SNR = -5
SEEN_LOW_COUNT = 20
TRAIN_CAP = 720
CLIP_SAMPLES = SAMPLE_RATE * 4
SKIP_SPEAKERS = frozenset({"p232", "p257"})
SEED = 20261201
LEARNING_RATE = 1e-3
GRAD_CLIP = 1.0
EPOCHS = 30
PATIENCE = 5
CROP = 16000
SYNTH_ROOT = Path("data") / "dns_synth"
CHECKPOINT = Path("checkpoints") / "nsnet2-dns.pt"
VOICEBANK_CHECKPOINT = Path("checkpoints") / "nsnet2.pt"


def mix_at_snr(
    clean: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return ``clean`` plus noise scaled to ``snr_db``. Powers are mean squares."""
    clean_values = np.asarray(clean, dtype=np.float64)
    noise_values = np.asarray(noise, dtype=np.float64)
    if clean_values.ndim != 1 or noise_values.ndim != 1:
        raise ValueError("clean and noise must be 1-d")
    if clean_values.size == 0 or float(np.mean(clean_values * clean_values)) == 0.0:
        raise ValueError("clean is silent")
    if noise_values.size == 0:
        raise ValueError("noise is silent")
    fitted = _fit_length(noise_values, clean_values.shape[0], rng)
    noise_power = float(np.mean(fitted * fitted))
    if noise_power == 0.0:
        raise ValueError("noise is silent")
    clean_power = float(np.mean(clean_values * clean_values))
    target_ratio = 10.0 ** (float(snr_db) / 10.0)
    scale = np.sqrt(clean_power / (noise_power * target_ratio))
    return clean_values + scale * fitted


def _fit_length(samples: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(samples, dtype=np.float64)
    if values.shape[0] == length:
        return np.array(values, dtype=np.float64, copy=True)
    if values.shape[0] > length:
        start = int(rng.integers(0, values.shape[0] - length + 1))
        return np.array(values[start : start + length], dtype=np.float64, copy=True)
    reps = int(np.ceil(length / values.shape[0])) + 1
    tiled = np.tile(values, reps)
    start = int(rng.integers(0, values.shape[0]))
    return tiled[start : start + length].copy()


def choose_holdout_family(names: list[str], requested: str | None = None) -> str:
    """Pick ``requested``, or the last alphabetical name when it is omitted."""
    ordered = sorted(names)
    if not ordered:
        raise ValueError("no noise families")
    choice = ordered[-1] if requested is None else requested
    if choice not in ordered:
        raise ValueError(f"unknown holdout family: {choice}")
    return choice


@dataclass(frozen=True)
class DnsClip:
    """One written mixture and the clean crop it was built from."""

    split: str
    family: str
    snr_db: int
    noisy_path: Path
    clean_path: Path
    source_name: str


@dataclass(frozen=True)
class MixManifest:
    """Train, early-stop, and holdout clips."""

    holdout_family: str
    train: list[DnsClip]
    val: list[DnsClip]
    holdout: list[DnsClip]


def build_manifest(
    clean_dir: str | Path,
    noise_dir: str | Path,
    output_dir: str | Path,
    *,
    holdout_family: str | None = None,
    seed: int = SEED,
) -> MixManifest:
    """Write 4-second mixes. Training SNRs stay in the seen families."""
    clean_root = Path(clean_dir)
    noise_root = Path(noise_dir)
    destination = Path(output_dir)
    families = sorted(path.name for path in noise_root.iterdir() if path.is_dir())
    holdout = choose_holdout_family(families, holdout_family)
    seen = [name for name in families if name != holdout]
    if not seen:
        raise ValueError("need a seen noise family")
    cleans = _clean_files(clean_root)
    if not cleans:
        raise ValueError("no clean files")
    rng = np.random.default_rng(seed)
    train_plan = _train_plan(cleans, seen, noise_root, rng)
    if not train_plan:
        raise ValueError("training mix is empty")
    val_plan = _cycle_plan(cleans, seen, noise_root, VAL_SNR, VAL_COUNT, rng)
    seen_family = seen[0]
    low_plan = _cycle_plan(cleans, [seen_family], noise_root, SEEN_LOW_SNR, SEEN_LOW_COUNT, rng)
    holdout_plan = _cycle_plan(cleans, [holdout], noise_root, HOLDOUT_SNR, HOLDOUT_COUNT, rng)
    train = _write_split(train_plan, "train", destination, rng)
    val = _write_split(val_plan, "val", destination, rng)
    holdout_clips = _write_split(holdout_plan + low_plan, "holdout", destination, rng)
    return MixManifest(holdout, train, val, holdout_clips)


def _clean_files(clean_dir: Path) -> list[Path]:
    chosen: list[Path] = []
    for path in sorted(clean_dir.glob("*.wav")):
        speaker = speaker_id(path.name)
        if speaker in SKIP_SPEAKERS:
            continue
        chosen.append(path)
    return chosen


def _noise_files(noise_dir: Path, family: str) -> list[Path]:
    return sorted((noise_dir / family).glob("*.wav"))


def _train_plan(
    cleans: list[Path],
    seen: list[str],
    noise_dir: Path,
    rng: np.random.Generator,
) -> list[tuple[Path, Path, str, int]]:
    candidates: list[tuple[Path, Path, str, int]] = []
    for family in seen:
        for noise in _noise_files(noise_dir, family):
            for clean in cleans:
                for snr in TRAIN_SNRS:
                    candidates.append((clean, noise, family, snr))
    if not candidates:
        return []
    order = rng.permutation(len(candidates))
    return [candidates[int(index)] for index in order[:TRAIN_CAP]]


def _cycle_plan(
    cleans: list[Path],
    families: list[str],
    noise_dir: Path,
    snr: int,
    count: int,
    rng: np.random.Generator,
) -> list[tuple[Path, Path, str, int]]:
    pairs: list[tuple[Path, Path, str, int]] = []
    for family in families:
        for noise in _noise_files(noise_dir, family):
            for clean in cleans:
                pairs.append((clean, noise, family, snr))
    if not pairs:
        raise ValueError("no clips for this split")
    order = rng.permutation(len(pairs))
    shuffled = [pairs[int(index)] for index in order]
    return [shuffled[index % len(shuffled)] for index in range(count)]


def _write_split(
    plans: list[tuple[Path, Path, str, int]],
    split: str,
    output_dir: Path,
    rng: np.random.Generator,
) -> list[DnsClip]:
    noisy_dir = output_dir / split / "noisy"
    clean_dir = output_dir / split / "clean"
    noisy_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    clips: list[DnsClip] = []
    for index, (clean_path, noise_path, family, snr) in enumerate(plans):
        clean = _fit_length(read_mono_wav(clean_path), CLIP_SAMPLES, rng)
        mixed = mix_at_snr(clean, read_mono_wav(noise_path), snr, rng)
        name = f"{split}_{index:04d}.wav"
        noisy_out = noisy_dir / name
        clean_out = clean_dir / name
        _write_wav(noisy_out, mixed)
        _write_wav(clean_out, clean)
        clips.append(DnsClip(split, family, int(snr), noisy_out, clean_out, clean_path.name))
    return clips


def _write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = np.round(np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def _pair_paths(root: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for noisy in sorted((root / "noisy").glob("*.wav")):
        clean = root / "clean" / noisy.name
        if clean.is_file():
            pairs.append((noisy, clean))
    return pairs


def _train_dns(root: Path, holdout_family: str) -> int:
    import torch

    from latenvox.metrics import si_sdr_db
    from latenvox.nsnet2 import NsNet2, NsNet2Gain, enhancement_loss
    from latenvox.stream import StreamProcessor

    train_pairs = _pair_paths(root / "train")
    val_pairs = _pair_paths(root / "val")
    if not train_pairs or not val_pairs:
        print("empty DNS split", file=sys.stderr)
        return 2

    def crop_pair(
        noisy: np.ndarray,
        clean: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        limit = min(len(noisy), len(clean))
        limit -= limit % HOP_SAMPLES
        if limit < CROP:
            return None
        start_max = (limit - CROP) // HOP_SAMPLES
        start = int(torch.randint(0, start_max + 1, ()).item()) * HOP_SAMPLES
        return noisy[start : start + CROP], clean[start : start + CROP]

    class CropDataset(torch.utils.data.Dataset[tuple[torch.Tensor, torch.Tensor]]):
        def __init__(self, pairs: list[tuple[Path, Path]]) -> None:
            self.pairs = pairs

        def __len__(self) -> int:
            return len(self.pairs)

        def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
            noisy_path, clean_path = self.pairs[index]
            cropped = crop_pair(read_mono_wav(noisy_path), read_mono_wav(clean_path))
            if cropped is None:
                zeros = np.zeros(CROP, dtype=np.float64)
                return torch.from_numpy(zeros), torch.from_numpy(zeros)
            return torch.from_numpy(cropped[0]), torch.from_numpy(cropped[1])

    def validation_si_sdr(model: NsNet2) -> float:
        probe = NsNet2(fc=model.fc, gru=model.gru, mid=model.mid, bins=model.bins)
        probe.load_state_dict(model.state_dict())
        scores: list[float] = []
        for noisy_path, clean_path in val_pairs:
            noisy = read_mono_wav(noisy_path)
            clean = read_mono_wav(clean_path)
            limit = min(len(noisy), len(clean))
            limit -= limit % HOP_SAMPLES
            if limit <= 0:
                continue
            rendered = _render_hops(noisy[:limit], StreamProcessor(gain=NsNet2Gain(probe)))
            reference, estimate = _scored_pair(clean[:limit], rendered)
            scores.append(si_sdr_db(reference, estimate))
        if not scores:
            return float("-inf")
        return float(np.mean(scores))

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 8 if device.type == "cuda" else 4
    model = NsNet2().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_score = float("-inf")
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    wait = 0
    loader = torch.utils.data.DataLoader(
        CropDataset(train_pairs),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    for _epoch in range(EPOCHS):
        model.train()
        for noisy_batch, clean_batch in loader:
            losses: list[torch.Tensor] = []
            optimizer.zero_grad()
            for noisy, clean in zip(noisy_batch, clean_batch, strict=True):
                losses.append(enhancement_loss(model, noisy.numpy(), clean.numpy()))
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
        score = validation_si_sdr(model)
        print(f"validation_si_sdr_db={score:.6f}")
        if score > best_score:
            best_score = score
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "fc": model.fc,
            "gru": model.gru,
            "mid": model.mid,
            "bins": model.bins,
            "seed": SEED,
            "validation_si_sdr": best_score,
            "holdout_family": holdout_family,
        },
        CHECKPOINT,
    )
    print(f"checkpoint={CHECKPOINT}")
    return 0


def _render_hops(samples: np.ndarray, processor: object) -> np.ndarray:
    from latenvox.stream import StreamProcessor

    if not isinstance(processor, StreamProcessor):
        raise TypeError("processor must be a StreamProcessor")
    blocks: list[np.ndarray] = []
    for start in range(0, len(samples), HOP_SAMPLES):
        hop = np.array(samples[start : start + HOP_SAMPLES], dtype=np.float64, copy=True)
        blocks.append(processor.process_block(hop))
    return np.concatenate(blocks)


def _scored_pair(clean: np.ndarray, rendered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    aligned = rendered[ALIGNMENT_LAG_SAMPLES:]
    length = min(len(clean), len(aligned))
    edge = SAMPLES_BEFORE_FIRST_CONTENT
    if length <= 2 * edge:
        return clean[:length], aligned[:length]
    return clean[edge : length - edge], aligned[edge : length - edge]


def _load_checkpoint(path: Path) -> object:
    import torch

    from latenvox.nsnet2 import NsNet2, NsNet2Gain

    payload = torch.load(path, map_location="cpu", weights_only=False)
    module = NsNet2(
        fc=int(payload["fc"]),
        gru=int(payload["gru"]),
        mid=int(payload["mid"]),
        bins=int(payload["bins"]),
    )
    module.load_state_dict(payload["state_dict"])
    module.cpu()
    module.eval()
    return NsNet2Gain(module)


def _mean_si_sdr(pairs: list[tuple[Path, Path]], gain: object | None) -> tuple[float, list[np.ndarray]]:
    from latenvox.metrics import si_sdr_db
    from latenvox.stream import StreamProcessor

    scores: list[float] = []
    clips: list[np.ndarray] = []
    for noisy_path, clean_path in pairs:
        noisy = read_mono_wav(noisy_path)
        clean = read_mono_wav(clean_path)
        limit = min(len(noisy), len(clean))
        limit -= limit % HOP_SAMPLES
        if limit <= 0:
            continue
        processor = StreamProcessor() if gain is None else StreamProcessor(gain=gain)
        reset = getattr(gain, "reset", None)
        if callable(reset):
            reset()
        rendered = _render_hops(noisy[:limit], processor)
        reference, estimate = _scored_pair(clean[:limit], rendered)
        scores.append(si_sdr_db(reference, estimate))
        clips.append(estimate)
    if not scores:
        raise ValueError("holdout mix produced no scores")
    return float(np.mean(scores)), clips


def _evaluate() -> int:
    missing = [str(path) for path in (VOICEBANK_CHECKPOINT, CHECKPOINT) if not path.is_file()]
    if missing:
        print("missing checkpoint: " + ", ".join(missing), file=sys.stderr)
        return 2
    holdout = SYNTH_ROOT / "holdout"
    pairs = _pair_paths(holdout) if holdout.is_dir() else []
    if not pairs:
        print(f"missing holdout mix: {holdout}", file=sys.stderr)
        return 2
    from latenvox.metrics import dnsmos_means

    voice_gain = _load_checkpoint(VOICEBANK_CHECKPOINT)
    dns_gain = _load_checkpoint(CHECKPOINT)
    raw_db, raw_clips = _mean_si_sdr(pairs, None)
    voice_db, voice_clips = _mean_si_sdr(pairs, voice_gain)
    dns_db, dns_clips = _mean_si_sdr(pairs, dns_gain)
    print(f"si_sdr_unprocessed_db={raw_db:.6f}")
    print(f"si_sdr_voicebank_db={voice_db:.6f}")
    print(f"si_sdr_dns_db={dns_db:.6f}")
    si_sdr_vs_voice = dns_db > voice_db
    si_sdr_vs_raw = dns_db > raw_db
    print(f"bar_dns_si_sdr_gt_voicebank={'pass' if si_sdr_vs_voice else 'fail'}")
    print(f"bar_dns_si_sdr_gt_unprocessed={'pass' if si_sdr_vs_raw else 'fail'}")
    bars = [si_sdr_vs_voice, si_sdr_vs_raw]
    model_path = os.environ.get("DNSMOS_ONNX")
    if model_path:
        raw_sig, raw_bak, raw_ovrl = dnsmos_means(raw_clips, model_path)
        voice_sig, voice_bak, voice_ovrl = dnsmos_means(voice_clips, model_path)
        dns_sig, dns_bak, dns_ovrl = dnsmos_means(dns_clips, model_path)
        print(f"dnsmos_unprocessed_sig={raw_sig:.6f}")
        print(f"dnsmos_unprocessed_bak={raw_bak:.6f}")
        print(f"dnsmos_unprocessed_ovrl={raw_ovrl:.6f}")
        print(f"dnsmos_voicebank_sig={voice_sig:.6f}")
        print(f"dnsmos_voicebank_bak={voice_bak:.6f}")
        print(f"dnsmos_voicebank_ovrl={voice_ovrl:.6f}")
        print(f"dnsmos_dns_sig={dns_sig:.6f}")
        print(f"dnsmos_dns_bak={dns_bak:.6f}")
        print(f"dnsmos_dns_ovrl={dns_ovrl:.6f}")
        bak_vs_raw = dns_bak > raw_bak
        bak_vs_voice = dns_bak > voice_bak
        sig_bar = dns_sig >= raw_sig - 0.15
        print(f"bar_dns_bak_gt_unprocessed={'pass' if bak_vs_raw else 'fail'}")
        print(f"bar_dns_bak_gt_voicebank={'pass' if bak_vs_voice else 'fail'}")
        print(f"bar_dns_sig_within_0.15={'pass' if sig_bar else 'fail'}")
        bars.extend((bak_vs_raw, bak_vs_voice, sig_bar))
    return 0 if all(bars) else 1


def main(argv: list[str] | None = None) -> int:
    """Build the capped mix and train, or score checkpoints when ``--eval`` is set."""
    parser = argparse.ArgumentParser(description="Train NSNet2 on a capped DNS mix.")
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args(argv)
    if args.eval:
        return _evaluate()
    missing = [name for name in ("DNS_CLEAN_DIR", "DNS_NOISE_DIR") if not os.environ.get(name)]
    if missing:
        print("Set DNS_CLEAN_DIR and DNS_NOISE_DIR.", file=sys.stderr)
        return 2
    noise_dir = Path(os.environ["DNS_NOISE_DIR"])
    clean_dir = Path(os.environ["DNS_CLEAN_DIR"])
    families = (
        sorted(path.name for path in noise_dir.iterdir() if path.is_dir())
        if noise_dir.is_dir()
        else []
    )
    if len(families) < 2:
        print("Need at least two noise-family subdirectories.", file=sys.stderr)
        return 2
    requested = os.environ.get("DNS_HOLDOUT_FAMILY") or None
    try:
        manifest = build_manifest(
            clean_dir,
            noise_dir,
            SYNTH_ROOT,
            holdout_family=requested,
        )
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return _train_dns(SYNTH_ROOT, manifest.holdout_family)


if __name__ == "__main__":
    raise SystemExit(main())
