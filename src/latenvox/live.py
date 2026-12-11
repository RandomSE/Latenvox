"""Duplex sounddevice boundary. Construction does not open a device."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

from latenvox.config import DNS_ACCOUNTED_LATENCY_MS, HOP_SAMPLES, SAMPLE_RATE
from latenvox.stream import StreamProcessor

_LOOPBACK_PEAK_FLOOR = 1e-3


class LiveLoop:
    """Mono callback loop around one StreamProcessor."""

    def __init__(
        self,
        processor: StreamProcessor | None = None,
        *,
        bypass: bool = False,
    ) -> None:
        self.sample_rate = SAMPLE_RATE
        self.block_size = HOP_SAMPLES
        self.channels = 1
        self.device_dtype = np.dtype("float32")
        self.processor = StreamProcessor() if processor is None else processor
        # Separate passthrough so bypass does not call the enhanced gain.
        self._passthrough = StreamProcessor()
        self.bypass = bypass
        self._stream: object | None = None
        self.rendered_block: np.ndarray | None = None
        self._hop = np.zeros(HOP_SAMPLES, dtype=np.float64)
        self._rendered = np.zeros(HOP_SAMPLES, dtype=np.float32)

    def open(self) -> None:
        """Start a one-channel float32 duplex stream at the contract block size."""
        self.close()
        import sounddevice as sd

        self._stream = sd.Stream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=self.channels,
            dtype=self.device_dtype,
            callback=self._on_audio,
        )
        self._stream.start()

    def close(self) -> None:
        """Stop the device when one is open, and thaw the hop heap."""
        stream = self._stream
        self._stream = None
        if stream is not None:
            stream.stop()
            stream.close()
        self.processor.release()
        self._passthrough.release()

    def _on_audio(
        self,
        indata: np.ndarray,
        outdata: np.ndarray,
        frames: int,
        time_info: object,
        status: object,
    ) -> None:
        """Duplex hop. Tests call this without ``open``."""
        del frames, time_info, status
        np.copyto(self._hop, indata[:, 0])
        processor = self._passthrough if self.bypass else self.processor
        processed = processor.process_block(self._hop)
        self._rendered[:] = processed
        outdata[:, 0] = self._rendered
        self.rendered_block = self._rendered


def _correlation_lag(recorded: np.ndarray, sent: np.ndarray) -> int:
    recorded_f = np.asarray(recorded, dtype=np.float64)
    sent_f = np.asarray(sent, dtype=np.float64)
    correlation = np.correlate(recorded_f, sent_f, mode="full")
    return int(np.argmax(np.abs(correlation))) - (len(sent_f) - 1)


def _measure() -> int:
    """Open the duplex device, emit one impulse, and print the loopback lag."""
    if os.environ.get("LATENVOX_LIVE") != "1":
        print("Set LATENVOX_LIVE=1 to open the duplex stream.", file=sys.stderr)
        return 2
    import sounddevice as sd

    captured: list[np.ndarray] = []
    sent_blocks: list[np.ndarray] = []
    impulse_pending = True

    def callback(
        indata: np.ndarray,
        outdata: np.ndarray,
        frames: int,
        time_info: object,
        status: object,
    ) -> None:
        nonlocal impulse_pending
        del frames, time_info, status
        block = np.zeros(HOP_SAMPLES, dtype=np.float32)
        if impulse_pending:
            block[0] = 1.0
            impulse_pending = False
        outdata[:, 0] = block
        sent_blocks.append(block.copy())
        captured.append(np.array(indata[:, 0], dtype=np.float32, copy=True))

    stream = sd.Stream(
        samplerate=SAMPLE_RATE,
        blocksize=HOP_SAMPLES,
        channels=1,
        dtype="float32",
        callback=callback,
    )
    stream.start()
    try:
        sd.sleep(1000)
        latency = stream.latency
    finally:
        stream.stop()
        stream.close()
    if isinstance(latency, tuple):
        input_latency = float(latency[0])
        output_latency = float(latency[1])
    else:
        input_latency = float(latency)
        output_latency = float(latency)
    print(f"portaudio_input_latency_s={input_latency:.6f}")
    print(f"portaudio_output_latency_s={output_latency:.6f}")
    print(f"algorithmic_latency_ms={float(DNS_ACCOUNTED_LATENCY_MS):.6f}")
    recorded = np.concatenate(captured) if captured else np.zeros(0, dtype=np.float32)
    sent = np.concatenate(sent_blocks) if sent_blocks else np.zeros(0, dtype=np.float32)
    peak = float(np.max(np.abs(recorded))) if recorded.size else 0.0
    if peak < _LOOPBACK_PEAK_FLOOR or sent.size == 0:
        print("loopback=unmeasured")
        return 2
    print(f"loopback_lag_samples={_correlation_lag(recorded, sent)}")
    return 0


def _render_clip(samples: np.ndarray, processor: StreamProcessor) -> np.ndarray:
    blocks: list[np.ndarray] = []
    usable = len(samples) - (len(samples) % HOP_SAMPLES)
    for start in range(0, usable, HOP_SAMPLES):
        hop = np.array(samples[start : start + HOP_SAMPLES], dtype=np.float64, copy=True)
        blocks.append(processor.process_block(hop))
    return np.concatenate(blocks)


def _shipped_room_gain() -> object:
    import torch

    from latenvox.nsnet2 import NsNet2
    from latenvox.onnx_gain import ship_hop

    dns_path = Path("checkpoints") / "nsnet2-dns.pt"
    voice_path = Path("checkpoints") / "nsnet2.pt"
    path = dns_path if dns_path.is_file() else voice_path
    if not path.is_file():
        raise FileNotFoundError(path)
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
    return ship_hop(module, Path("checkpoints"))


def _score_rooms() -> int:
    """Score room wavs with bypass and the shipped ONNX gain. Writes no recordings."""
    rooms = os.environ.get("LATENVOX_ROOMS")
    dnsmos = os.environ.get("DNSMOS_ONNX")
    if not rooms or not dnsmos:
        print("Set LATENVOX_ROOMS and DNSMOS_ONNX.", file=sys.stderr)
        return 2
    from latenvox.data import read_mono_wav
    from latenvox.metrics import dnsmos_means

    wavs = sorted(Path(rooms).glob("*.wav"))
    if not wavs:
        print("no room recordings", file=sys.stderr)
        return 2
    try:
        gain = _shipped_room_gain()
    except FileNotFoundError as exc:
        print(f"missing checkpoint: {exc}", file=sys.stderr)
        return 2
    bypass_clips: list[np.ndarray] = []
    enhanced_clips: list[np.ndarray] = []
    for path in wavs:
        samples = read_mono_wav(path)
        if len(samples) < HOP_SAMPLES:
            continue
        bypass_clips.append(_render_clip(samples, StreamProcessor()))
        reset = getattr(gain, "reset", None)
        if callable(reset):
            reset()
        enhanced_clips.append(_render_clip(samples, StreamProcessor(gain=gain)))
    if not bypass_clips:
        print("no room recordings", file=sys.stderr)
        return 2
    bypass_sig, bypass_bak, bypass_ovrl = dnsmos_means(bypass_clips, dnsmos)
    enhanced_sig, enhanced_bak, enhanced_ovrl = dnsmos_means(enhanced_clips, dnsmos)
    print(f"dnsmos_bypass_sig={bypass_sig:.6f}")
    print(f"dnsmos_bypass_bak={bypass_bak:.6f}")
    print(f"dnsmos_bypass_ovrl={bypass_ovrl:.6f}")
    print(f"dnsmos_enhanced_sig={enhanced_sig:.6f}")
    print(f"dnsmos_enhanced_bak={enhanced_bak:.6f}")
    print(f"dnsmos_enhanced_ovrl={enhanced_ovrl:.6f}")
    if enhanced_bak > bypass_bak and enhanced_sig >= bypass_sig - 0.15:
        return 0
    return 1


def main(argv: list[str] | None = None) -> int:
    """Measure loopback delay, or score room recordings with DNSMOS."""
    parser = argparse.ArgumentParser(description="Duplex live loop.")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--score-rooms", action="store_true")
    args = parser.parse_args(argv)
    if args.measure:
        return _measure()
    if args.score_rooms:
        return _score_rooms()
    print("Pass --measure or --score-rooms.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
