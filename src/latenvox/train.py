"""VoiceBank trainer. Pytest does not call this module."""

from __future__ import annotations

import argparse
import os
import sys
import wave
from pathlib import Path

import numpy as np
import torch

from latenvox.config import (
    ALIGNMENT_LAG_SAMPLES,
    HOP_SAMPLES,
    SAMPLES_BEFORE_FIRST_CONTENT,
)
from latenvox.data import TEST_SPEAKERS, VALIDATION_SPEAKER, WavPair, load_pairs, split_by_speaker
from latenvox.gain import DecisionDirectedWiener
from latenvox.metrics import dnsmos_means, si_sdr_db
from latenvox.nsnet2 import NsNet2, NsNet2Gain, enhancement_loss
from latenvox.stream import StreamProcessor

ENV_VARS = (
    "VOICEBANK_TRAIN_NOISY",
    "VOICEBANK_TRAIN_CLEAN",
    "VOICEBANK_TEST_NOISY",
    "VOICEBANK_TEST_CLEAN",
)
CHECKPOINT = Path("checkpoints") / "nsnet2.pt"


def _missing(names: tuple[str, ...]) -> list[str]:
    return [name for name in names if not os.environ.get(name)]


def _render(samples: np.ndarray, processor: StreamProcessor) -> np.ndarray:
    blocks = []
    for start in range(0, len(samples) - len(samples) % HOP_SAMPLES, HOP_SAMPLES):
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


def _hop_pair(pair: WavPair) -> tuple[np.ndarray, np.ndarray] | None:
    noisy, clean = pair.load()
    limit = min(len(noisy), len(clean))
    limit -= limit % HOP_SAMPLES
    if limit <= 0:
        return None
    return noisy[:limit].copy(), clean[:limit].copy()


def _sample_count(path: Path) -> int:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes()


class _CropDataset(torch.utils.data.Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """One random crop per clip. Short clips are left out of the dataset."""

    def __init__(self, clips: list[WavPair], crop: int) -> None:
        self.clips = [
            pair
            for pair in clips
            if _sample_count(pair.noisy_path) >= crop and _sample_count(pair.clean_path) >= crop
        ]
        self.crop = crop

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        noisy, clean = self.clips[index].load()
        cropped = _crop(noisy, clean, self.crop)
        if cropped is None:
            zeros = np.zeros(self.crop, dtype=np.float64)
            return torch.from_numpy(zeros), torch.from_numpy(zeros)
        return torch.from_numpy(cropped[0]), torch.from_numpy(cropped[1])


def _crop(noisy: np.ndarray, clean: np.ndarray, crop: int) -> tuple[np.ndarray, np.ndarray] | None:
    limit = min(len(noisy), len(clean))
    limit -= limit % HOP_SAMPLES
    if limit < crop:
        return None
    start_max = (limit - crop) // HOP_SAMPLES
    start = int(torch.randint(0, start_max + 1, ()).item()) * HOP_SAMPLES
    return noisy[start : start + crop], clean[start : start + crop]


def _validation_si_sdr(model: NsNet2, clips: list[WavPair]) -> float:
    chosen = clips[:8]
    probe = NsNet2(fc=model.fc, gru=model.gru, mid=model.mid, bins=model.bins)
    probe.load_state_dict(model.state_dict())
    scores: list[float] = []
    for pair in chosen:
        loaded = _hop_pair(pair)
        if loaded is None:
            continue
        noisy, clean = loaded
        rendered = _render(noisy, StreamProcessor(gain=NsNet2Gain(probe)))
        reference, estimate = _scored_pair(clean, rendered)
        scores.append(si_sdr_db(reference, estimate))
    if not scores:
        return float("-inf")
    return float(np.mean(scores))


def _train(args: argparse.Namespace) -> int:
    missing = _missing(ENV_VARS)
    if missing:
        print(
            "Missing VoiceBank paths. Set VOICEBANK_TRAIN_NOISY, "
            "VOICEBANK_TRAIN_CLEAN, VOICEBANK_TEST_NOISY, and VOICEBANK_TEST_CLEAN.",
            file=sys.stderr,
        )
        return 2
    train_pairs, train_skipped = load_pairs(
        Path(os.environ["VOICEBANK_TRAIN_NOISY"]),
        Path(os.environ["VOICEBANK_TRAIN_CLEAN"]),
    )
    test_pairs, test_skipped = load_pairs(
        Path(os.environ["VOICEBANK_TEST_NOISY"]),
        Path(os.environ["VOICEBANK_TEST_CLEAN"]),
    )
    print(f"skipped_names={train_skipped + test_skipped}")
    train_clips, validation_clips, test_from_train = split_by_speaker(train_pairs)
    _test_from_dirs_train, _validation_from_test, test_clips = split_by_speaker(test_pairs)
    del test_from_train, _test_from_dirs_train, _validation_from_test
    empty = [
        name
        for name, bucket in (
            ("train", train_clips),
            (f"validation ({VALIDATION_SPEAKER})", validation_clips),
            (f"test ({', '.join(sorted(TEST_SPEAKERS))})", test_clips),
        )
        if not bucket
    ]
    if empty:
        print("empty bucket: " + ", ".join(empty), file=sys.stderr)
        return 2

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 8 if device.type == "cuda" else 4
    model = NsNet2().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_score = float("-inf")
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    wait = 0
    dataset = _CropDataset(train_clips, args.crop)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    for _epoch in range(args.epochs):
        model.train()
        for noisy_batch, clean_batch in loader:
            losses: list[torch.Tensor] = []
            optimizer.zero_grad()
            for noisy, clean in zip(noisy_batch, clean_batch, strict=True):
                losses.append(enhancement_loss(model, noisy.numpy(), clean.numpy()))
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
        score = _validation_si_sdr(model, validation_clips)
        print(f"validation_si_sdr_db={score:.6f}")
        if score > best_score:
            best_score = score
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                break
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "fc": model.fc,
            "gru": model.gru,
            "mid": model.mid,
            "bins": model.bins,
            "seed": args.seed,
            "validation_si_sdr": best_score,
        },
        CHECKPOINT,
    )
    print(f"checkpoint={CHECKPOINT}")
    return 0


def _mean_si_sdr(pairs: list[WavPair], gain: object | None) -> tuple[float, list[np.ndarray]]:
    scores: list[float] = []
    clips: list[np.ndarray] = []
    for pair in pairs:
        loaded = _hop_pair(pair)
        if loaded is None:
            continue
        noisy, clean = loaded
        processor = StreamProcessor() if gain is None else StreamProcessor(gain=gain)
        if gain is not None and hasattr(gain, "reset"):
            gain.reset()
        rendered = _render(noisy, processor)
        reference, estimate = _scored_pair(clean, rendered)
        scores.append(si_sdr_db(reference, estimate))
        clips.append(estimate)
    return float(np.mean(scores)), clips


def _evaluate() -> int:
    if not CHECKPOINT.is_file():
        print(f"missing checkpoint: {CHECKPOINT}", file=sys.stderr)
        return 2
    missing = _missing(("VOICEBANK_TEST_NOISY", "VOICEBANK_TEST_CLEAN"))
    if missing:
        print(
            "Missing VoiceBank test paths. Set VOICEBANK_TEST_NOISY and VOICEBANK_TEST_CLEAN.",
            file=sys.stderr,
        )
        return 2
    _train_ignored, _validation, test_clips = split_by_speaker(
        load_pairs(
            Path(os.environ["VOICEBANK_TEST_NOISY"]),
            Path(os.environ["VOICEBANK_TEST_CLEAN"]),
        )[0]
    )
    del _train_ignored, _validation
    if not test_clips:
        print("empty bucket: test (p232, p257)", file=sys.stderr)
        return 2
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = NsNet2(
        fc=int(payload["fc"]),
        gru=int(payload["gru"]),
        mid=int(payload["mid"]),
        bins=int(payload["bins"]),
    )
    model.load_state_dict(payload["state_dict"])
    passthrough_db, passthrough_clips = _mean_si_sdr(test_clips, None)
    wiener_db, wiener_clips = _mean_si_sdr(test_clips, DecisionDirectedWiener())
    nsnet_db, nsnet_clips = _mean_si_sdr(test_clips, NsNet2Gain(model))
    print(f"si_sdr_passthrough_db={passthrough_db:.6f}")
    print(f"si_sdr_wiener_db={wiener_db:.6f}")
    print(f"si_sdr_nsnet2_db={nsnet_db:.6f}")
    si_sdr_pass = nsnet_db > wiener_db
    print(f"bar_nsnet2_si_sdr_gt_wiener={'pass' if si_sdr_pass else 'fail'}")
    bars = [si_sdr_pass]
    model_path = os.environ.get("DNSMOS_ONNX")
    if model_path:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            onnxruntime = None
        if onnxruntime is not None:
            raw_sig, raw_bak, raw_ovrl = dnsmos_means(passthrough_clips, model_path)
            wiener_sig, wiener_bak, wiener_ovrl = dnsmos_means(wiener_clips, model_path)
            nsnet_sig, nsnet_bak, nsnet_ovrl = dnsmos_means(nsnet_clips, model_path)
            print(f"dnsmos_passthrough_sig={raw_sig:.6f}")
            print(f"dnsmos_passthrough_bak={raw_bak:.6f}")
            print(f"dnsmos_passthrough_ovrl={raw_ovrl:.6f}")
            print(f"dnsmos_wiener_sig={wiener_sig:.6f}")
            print(f"dnsmos_wiener_bak={wiener_bak:.6f}")
            print(f"dnsmos_wiener_ovrl={wiener_ovrl:.6f}")
            print(f"dnsmos_nsnet2_sig={nsnet_sig:.6f}")
            print(f"dnsmos_nsnet2_bak={nsnet_bak:.6f}")
            print(f"dnsmos_nsnet2_ovrl={nsnet_ovrl:.6f}")
            bak_pass = nsnet_bak > wiener_bak
            sig_pass = nsnet_sig >= raw_sig - 0.15
            print(f"bar_nsnet2_bak_gt_wiener={'pass' if bak_pass else 'fail'}")
            print(f"bar_nsnet2_sig_within_0.15={'pass' if sig_pass else 'fail'}")
            bars.extend((bak_pass, sig_pass))
    return 0 if all(bars) else 1


def main(argv: list[str] | None = None) -> int:
    """Train NsNet2, or score a checkpoint when ``--eval`` is set."""
    parser = argparse.ArgumentParser(description="Train or evaluate causal NSNet2.")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--crop", type=int, default=16000)
    args = parser.parse_args(argv)
    if args.eval:
        return _evaluate()
    return _train(args)


if __name__ == "__main__":
    raise SystemExit(main())
