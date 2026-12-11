"""One-hop NSNet2 graph. The host owns the STFT and the overlap-add."""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from latenvox.config import (
    ALIGNMENT_LAG_SAMPLES,
    HOP_SAMPLES,
    SAMPLE_RATE,
    SAMPLES_BEFORE_FIRST_CONTENT,
)
from latenvox.metrics import si_sdr_db
from latenvox.nsnet2 import NsNet2
from latenvox.stream import StreamProcessor

HOP_OPSET = 17
FP32_FILENAME = "nsnet2-hop-fp32.onnx"
INT8_FILENAME = "nsnet2-hop-int8.onnx"
_SI_SDR_TOLERANCE_DB = 0.3
_OVRL_TOLERANCE = 0.1
_TIMER_RESOLUTION_REQUESTED = False
_HEAP_HOLDERS = 0


def _acquire_runtime_heap() -> None:
    """Freeze the export heap once, and count each live gain that needs it."""
    global _HEAP_HOLDERS
    if _HEAP_HOLDERS == 0:
        gc.collect()
        gc.freeze()
    _HEAP_HOLDERS += 1


def _drop_runtime_heap() -> None:
    """Thaw the heap only when the last gain has released it."""
    global _HEAP_HOLDERS
    if _HEAP_HOLDERS == 0:
        return
    _HEAP_HOLDERS -= 1
    if _HEAP_HOLDERS == 0:
        gc.unfreeze()


def _request_windows_timer_resolution() -> None:
    """Ask Windows for a 1 ms timer so a hop is not parked on the 15.6 ms quantum."""
    global _TIMER_RESOLUTION_REQUESTED
    if _TIMER_RESOLUTION_REQUESTED or os.name != "nt":
        return
    import ctypes

    ctypes.WinDLL("winmm").timeBeginPeriod(1)
    _TIMER_RESOLUTION_REQUESTED = True


def _boost_process_threads() -> None:
    """Raise this process so the one intra-op worker is not preempted for 10 ms.

    ONNX Runtime runs the hop on a pool thread. A normal-priority worker is
    what crosses the budget; the calling thread waiting on it is not the cost.
    """
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class ThreadEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", ctypes.c_long),
            ("tpDeltaPri", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00000080)
    kernel.GetCurrentProcessId.restype = wintypes.DWORD
    kernel.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.OpenThread.restype = ctypes.c_void_p
    kernel.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.Thread32First.argtypes = [ctypes.c_void_p, ctypes.POINTER(ThreadEntry)]
    kernel.Thread32Next.argtypes = [ctypes.c_void_p, ctypes.POINTER(ThreadEntry)]
    kernel.Thread32First.restype = wintypes.BOOL
    kernel.Thread32Next.restype = wintypes.BOOL
    snapshot = kernel.CreateToolhelp32Snapshot(0x00000004, 0)
    if not snapshot or snapshot == ctypes.c_void_p(-1).value:
        return
    entry = ThreadEntry()
    entry.dwSize = ctypes.sizeof(ThreadEntry)
    pid = kernel.GetCurrentProcessId()
    walking = bool(kernel.Thread32First(snapshot, ctypes.byref(entry)))
    while walking:
        if entry.th32OwnerProcessID == pid:
            handle = kernel.OpenThread(0x0020, False, entry.th32ThreadID)
            if handle:
                kernel.SetThreadPriority(handle, 15)
                kernel.CloseHandle(handle)
        walking = bool(kernel.Thread32Next(snapshot, ctypes.byref(entry)))
    kernel.CloseHandle(snapshot)


class _HopExport(nn.Module):
    """Trace a single batched frame. The 1-d step branch stays out of the graph."""

    def __init__(self, module: NsNet2) -> None:
        super().__init__()
        self.module = module

    def forward(
        self,
        log_power: torch.Tensor,
        hidden_1: torch.Tensor,
        hidden_2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.module.step(log_power, hidden_1, hidden_2)


class BoundHopSession:
    """One session, one IO binding, buffers reused for every hop."""

    def __init__(self, session: ort.InferenceSession, gru: int, bins: int) -> None:
        self.session = session
        self.log_power = np.zeros((1, bins), dtype=np.float32)
        self.h1 = np.zeros((1, 1, gru), dtype=np.float32)
        self.h2 = np.zeros((1, 1, gru), dtype=np.float32)
        self.gain = np.zeros((1, bins), dtype=np.float32)
        self.h1_out = np.zeros((1, 1, gru), dtype=np.float32)
        self.h2_out = np.zeros((1, 1, gru), dtype=np.float32)
        self._binding = session.io_binding()
        self._bind_once()
        self._priority_ready = False

    def _bind_once(self) -> None:
        self._bind_input("log_power", self.log_power)
        self._bind_input("h1", self.h1)
        self._bind_input("h2", self.h2)
        self._bind_output("gain", self.gain)
        self._bind_output("h1_out", self.h1_out)
        self._bind_output("h2_out", self.h2_out)

    def _bind_input(self, name: str, values: np.ndarray) -> None:
        self._binding.bind_input(
            name=name,
            device_type="cpu",
            device_id=0,
            element_type=np.float32,
            shape=tuple(int(dim) for dim in values.shape),
            buffer_ptr=values.ctypes.data,
        )

    def _bind_output(self, name: str, values: np.ndarray) -> None:
        self._binding.bind_output(
            name=name,
            device_type="cpu",
            device_id=0,
            element_type=np.float32,
            shape=tuple(int(dim) for dim in values.shape),
            buffer_ptr=values.ctypes.data,
        )

    def run(self) -> None:
        """Run the bound hop and copy both GRU outputs into the next inputs."""
        if not self._priority_ready:
            _boost_process_threads()
            self._priority_ready = True
        self.session.run_with_iobinding(self._binding)
        np.copyto(self.h1, self.h1_out)
        np.copyto(self.h2, self.h2_out)


class OrtNsNet2Gain:
    """StreamProcessor gain backed by a bound one-hop session."""

    def __init__(self, bound: BoundHopSession, model_path: Path | None = None) -> None:
        self._bound = bound
        self.model_path = Path(model_path) if model_path is not None else Path()
        bins = int(bound.gain.shape[-1])
        self._power = np.empty(bins, dtype=np.float64)
        self._scratch = np.empty(bins, dtype=np.float64)
        self._gain64 = np.empty(bins, dtype=np.float64)
        self._holds_heap = False
        self._prime()

    def _prime(self) -> None:
        """One untimed hop so the first callback is not a cold start."""
        self._bound.log_power.fill(0.0)
        self.reset()
        self._bound.run()
        self.reset()
        self.hold_heap()

    def hold_heap(self) -> None:
        """Keep the export heap frozen until this gain releases it."""
        if getattr(self, "_holds_heap", False):
            return
        _acquire_runtime_heap()
        self._holds_heap = True

    def release_heap(self) -> None:
        """Drop this gain's hold. The heap thaws when no gain still holds it."""
        if not getattr(self, "_holds_heap", False):
            return
        self._holds_heap = False
        _drop_runtime_heap()

    def reset(self) -> None:
        """Zero both hidden states."""
        self._bound.h1.fill(0.0)
        self._bound.h2.fill(0.0)

    def __call__(self, spectrum: np.ndarray) -> np.ndarray:
        """Return a float64 gain of shape (161,) for this complex frame."""
        real = spectrum.real
        imag = spectrum.imag
        np.multiply(real, real, out=self._power)
        np.multiply(imag, imag, out=self._scratch)
        self._power += self._scratch
        np.maximum(self._power, 1e-12, out=self._power)
        np.log10(self._power, out=self._scratch)
        np.copyto(self._bound.log_power[0], self._scratch)
        self._bound.run()
        np.copyto(self._gain64, self._bound.gain[0])
        return self._gain64


def export_hop(module: NsNet2, path: str | Path) -> None:
    """Export one hop at opset 17 with the legacy tracer (``dynamo=False``)."""
    module.cpu()
    module.eval()
    wrapper = _HopExport(module).cpu().eval()
    log_power = torch.zeros(1, module.bins, dtype=torch.float32)
    hidden_1 = torch.zeros(1, 1, module.gru, dtype=torch.float32)
    hidden_2 = torch.zeros(1, 1, module.gru, dtype=torch.float32)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (log_power, hidden_1, hidden_2),
            str(destination),
            export_params=True,
            training=torch.onnx.TrainingMode.EVAL,
            input_names=["log_power", "h1", "h2"],
            output_names=["gain", "h1_out", "h2_out"],
            opset_version=HOP_OPSET,
            do_constant_folding=True,
            dynamo=False,
        )


def open_bound_session(
    path: str | Path,
    providers: list[str] | None = None,
) -> BoundHopSession:
    """Open a one-thread session and bind its hop buffers once."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # The CPU arena grows on some hops and that stall crosses the 10 ms budget.
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    # Flush denormals and keep the one worker spinning. Both cut the hop tail.
    options.add_session_config_entry("session.set_denormal_as_zero", "1")
    options.add_session_config_entry("session.intra_op.allow_spinning", "1")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    _request_windows_timer_resolution()
    chosen = ["CPUExecutionProvider"] if providers is None else list(providers)
    session = ort.InferenceSession(str(path), sess_options=options, providers=chosen)
    _boost_process_threads()
    log_shape = session.get_inputs()[0].shape
    hidden_shape = session.get_inputs()[1].shape
    bins = int(log_shape[-1])
    gru = int(hidden_shape[-1])
    return BoundHopSession(session, gru=gru, bins=bins)


def ship_hop(module: NsNet2, directory: str | Path) -> OrtNsNet2Gain:
    """Export FP32, keep dynamic int8 only when it clears the quality bar."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    fp32_path = folder / FP32_FILENAME
    export_hop(module, fp32_path)
    int8_path = folder / INT8_FILENAME
    chosen = fp32_path
    if _int8_keeps_quality(fp32_path, int8_path):
        chosen = int8_path
    else:
        print("quantization=rejected")
    providers = _tensorrt_providers(chosen, fp32_path)
    return OrtNsNet2Gain(open_bound_session(chosen, providers=providers), model_path=chosen)


def _tensorrt_providers(chosen: Path, fp32_path: Path) -> list[str] | None:
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        print("tensorrt=skipped")
        return None
    try:
        tensorrt = open_bound_session(
            chosen,
            providers=["TensorrtExecutionProvider", "CPUExecutionProvider"],
        )
        cpu = open_bound_session(chosen)
    except Exception:
        print("tensorrt=skipped")
        return None
    tensorrt_p95 = _p95_ms(tensorrt)
    cpu_p95 = _p95_ms(cpu)
    clean, mixture = _harmonic_mixture()
    tensorrt_score, _estimate = _score_stream(OrtNsNet2Gain(tensorrt), mixture, clean)
    cpu_score, _estimate = _score_stream(
        OrtNsNet2Gain(open_bound_session(fp32_path)),
        mixture,
        clean,
    )
    if tensorrt_p95 <= cpu_p95 and abs(tensorrt_score - cpu_score) <= _SI_SDR_TOLERANCE_DB:
        return ["TensorrtExecutionProvider", "CPUExecutionProvider"]
    print("tensorrt=skipped")
    return None


def _int8_keeps_quality(fp32_path: Path, int8_path: Path) -> bool:
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            str(fp32_path),
            str(int8_path),
            weight_type=QuantType.QInt8,
        )
        quantized = OrtNsNet2Gain(open_bound_session(int8_path), model_path=int8_path)
        probe = quantized(np.ones(161, dtype=np.complex128))
        if probe.shape != (161,) or not np.all(np.isfinite(probe)):
            return False
        reference = OrtNsNet2Gain(open_bound_session(fp32_path), model_path=fp32_path)
        clean, mixture = _harmonic_mixture()
        fp32_score, fp32_clip = _score_stream(reference, mixture, clean)
        int8_score, int8_clip = _score_stream(quantized, mixture, clean)
    except Exception:
        return False
    if not np.isfinite(int8_score) or not np.all(np.isfinite(int8_clip)):
        return False
    if abs(int8_score - fp32_score) > _SI_SDR_TOLERANCE_DB:
        return False
    model_path = os.environ.get("DNSMOS_ONNX")
    if not model_path:
        return True
    from latenvox.metrics import dnsmos_means

    _sig, _bak, fp32_ovrl = dnsmos_means([fp32_clip], model_path)
    _sig, _bak, int8_ovrl = dnsmos_means([int8_clip], model_path)
    return abs(int8_ovrl - fp32_ovrl) <= _OVRL_TOLERANCE


def _p95_ms(bound: BoundHopSession, hops: int = 2000, warmup: int = 10) -> float:
    elapsed_s = np.empty(hops, dtype=np.float64)
    measured = 0
    rng = np.random.default_rng(20261201)
    width = bound.log_power.shape[-1]
    for index in range(hops + warmup):
        np.copyto(bound.log_power[0], rng.standard_normal(width).astype(np.float32))
        started = time.perf_counter()
        bound.run()
        duration_s = time.perf_counter() - started
        if index >= warmup:
            elapsed_s[measured] = duration_s
            measured += 1
    return float(np.percentile(elapsed_s, 95) * 1000.0)


def _harmonic_mixture() -> tuple[np.ndarray, np.ndarray]:
    count = SAMPLE_RATE * 2
    time_s = np.arange(count, dtype=np.float64) / SAMPLE_RATE
    clean = 0.2 * (
        np.sin(2.0 * np.pi * 220.0 * time_s)
        + np.sin(2.0 * np.pi * 660.0 * time_s)
        + np.sin(2.0 * np.pi * 1400.0 * time_s)
    )
    noise = np.random.default_rng(20261201).standard_normal(count) * 0.1
    return clean, clean + noise


def _render(samples: np.ndarray, gain: OrtNsNet2Gain) -> np.ndarray:
    processor = StreamProcessor(gain=gain)
    blocks: list[np.ndarray] = []
    for start in range(0, len(samples), HOP_SAMPLES):
        hop = np.array(samples[start : start + HOP_SAMPLES], dtype=np.float64, copy=True)
        blocks.append(processor.process_block(hop))
    return np.concatenate(blocks)


def _score_stream(
    gain: OrtNsNet2Gain,
    mixture: np.ndarray,
    clean: np.ndarray,
) -> tuple[float, np.ndarray]:
    gain.reset()
    rendered = _render(mixture, gain)
    aligned = rendered[ALIGNMENT_LAG_SAMPLES:]
    length = min(len(clean), len(aligned))
    edge = SAMPLES_BEFORE_FIRST_CONTENT
    reference = clean[edge : length - edge]
    estimate = aligned[edge : length - edge]
    return si_sdr_db(reference, estimate), estimate
