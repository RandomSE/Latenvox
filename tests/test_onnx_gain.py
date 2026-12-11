"""One-hop ONNX Runtime gain. onnxruntime is required."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from latenvox import (
    ALIGNMENT_LAG_SAMPLES,
    HOP_SAMPLES,
    SAMPLE_RATE,
    SAMPLES_BEFORE_FIRST_CONTENT,
    StreamProcessor,
    si_sdr_db,
)
from latenvox.nsnet2 import NsNet2
from latenvox.onnx_gain import OrtNsNet2Gain, export_hop, open_bound_session, ship_hop
from tests.support import render


def test_import_latenvox_does_not_import_onnxruntime() -> None:
    code = (
        "import latenvox, sys; "
        "raise SystemExit(0 if 'onnxruntime' not in sys.modules else 1)"
    )
    completed = subprocess.run([sys.executable, "-c", code], check=False)
    assert completed.returncode == 0


def _published_net() -> NsNet2:
    torch.manual_seed(20261201)
    module = NsNet2().cpu().eval()
    assert (module.fc, module.gru, module.mid, module.bins) == (400, 400, 600, 161)
    return module


def test_bound_session_matches_step(tmp_path: pytest.TempPathFactory) -> None:
    module = _published_net()
    path = tmp_path / "hop.onnx"
    export_hop(module, path)
    model = onnx.load(str(path))
    default_opset = [entry.version for entry in model.opset_import if entry.domain == ""]
    assert default_opset == [17]
    bound = open_bound_session(path)
    session = bound.session
    assert [item.name for item in session.get_inputs()] == ["log_power", "h1", "h2"]
    assert [item.name for item in session.get_outputs()] == ["gain", "h1_out", "h2_out"]
    assert list(session.get_inputs()[0].shape) == [1, 161]
    assert list(session.get_inputs()[1].shape) == [1, 1, module.gru]
    assert list(session.get_inputs()[2].shape) == [1, 1, module.gru]
    options = session.get_session_options()
    assert options.intra_op_num_threads == 1
    assert options.inter_op_num_threads == 1
    assert "CPUExecutionProvider" in session.get_providers()
    log_power = bound.log_power
    hidden_1_buf = bound.h1
    hidden_2_buf = bound.h2
    gain_buf = bound.gain
    hidden_1_out = bound.h1_out
    hidden_2_out = bound.h2_out
    hidden_1 = torch.zeros(1, 1, module.gru)
    hidden_2 = torch.zeros(1, 1, module.gru)
    frames = np.random.default_rng(20261201).standard_normal((32, 161)).astype(np.float32)
    with torch.no_grad():
        for frame in frames:
            previous_1 = hidden_1.detach().clone()
            previous_2 = hidden_2.detach().clone()
            gain, hidden_1, hidden_2 = module.step(torch.from_numpy(frame.copy()), hidden_1, hidden_2)
            np.copyto(log_power[0], frame)
            np.copyto(hidden_1_buf, previous_1.numpy())
            np.copyto(hidden_2_buf, previous_2.numpy())
            bound.run()
            assert float(np.max(np.abs(gain_buf[0] - gain.detach().numpy()))) < 1e-4
            assert float(np.max(np.abs(hidden_1_out - hidden_1.detach().numpy()))) < 1e-4
            assert float(np.max(np.abs(hidden_2_out - hidden_2.detach().numpy()))) < 1e-4
    assert bound.log_power is log_power
    assert bound.h1 is hidden_1_buf
    assert bound.h2 is hidden_2_buf
    assert bound.gain is gain_buf
    assert bound.h1_out is hidden_1_out
    assert bound.h2_out is hidden_2_out


def test_two_thousand_hops_stay_inside_the_budget(tmp_path: pytest.TempPathFactory) -> None:
    module = _published_net()
    path = tmp_path / "hop.onnx"
    export_hop(module, path)
    bound = open_bound_session(path)
    hop_count = 2000
    warmup = 10
    elapsed_s = np.empty(hop_count, dtype=np.float64)
    measured = 0
    rng = np.random.default_rng(20261201)
    for index in range(hop_count + warmup):
        frame = rng.standard_normal(161).astype(np.float32)
        np.copyto(bound.log_power[0], frame)
        started = time.perf_counter()
        bound.run()
        duration_s = time.perf_counter() - started
        if index >= warmup:
            elapsed_s[measured] = duration_s
            measured += 1
    assert measured == hop_count
    p95_ms = float(np.percentile(elapsed_s, 95) * 1000.0)
    underruns = int(np.count_nonzero(elapsed_s >= 0.010))
    label = "hit" if p95_ms < 2.0 else "miss"
    print(f"p95_ms={p95_ms:.6f}")
    print(f"target_2ms={label}")
    assert p95_ms < 10.0
    assert underruns == 0


def test_one_release_keeps_the_heap_for_the_other_session() -> None:
    """One close thaws the heap only after the last holder lets go."""
    import latenvox.onnx_gain as onnx_gain

    onnx_gain._HEAP_HOLDERS = 0
    gc.unfreeze()
    first = OrtNsNet2Gain.__new__(OrtNsNet2Gain)
    second = OrtNsNet2Gain.__new__(OrtNsNet2Gain)
    try:
        first.hold_heap()
        first.hold_heap()
        second.hold_heap()
        frozen = gc.get_freeze_count()
        assert frozen > 0
        first.release_heap()
        assert gc.get_freeze_count() == frozen
        first.release_heap()
        assert gc.get_freeze_count() == frozen
        second.release_heap()
        assert gc.get_freeze_count() == 0
    finally:
        gc.unfreeze()
        onnx_gain._HEAP_HOLDERS = 0


def test_ci_skips_the_host_hop_budget() -> None:
    """GitHub runners are not this CPU. The 2 ms lock stays local."""
    workflow = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "not host_budget" in workflow


@pytest.mark.host_budget
def test_shipped_hop_p95_is_under_2ms(tmp_path: pytest.TempPathFactory) -> None:
    """The session ship_hop returns is the hop the callback runs."""
    module = _published_net()
    shipped = ship_hop(module, tmp_path)
    bound = shipped._bound
    hop_count = 2000
    warmup = 10
    elapsed_s = np.empty(hop_count, dtype=np.float64)
    measured = 0
    rng = np.random.default_rng(20261201)
    for index in range(hop_count + warmup):
        frame = rng.standard_normal(161).astype(np.float32)
        np.copyto(bound.log_power[0], frame)
        started = time.perf_counter()
        bound.run()
        duration_s = time.perf_counter() - started
        if index >= warmup:
            elapsed_s[measured] = duration_s
            measured += 1
    p95_ms = float(np.percentile(elapsed_s, 95) * 1000.0)
    underruns = int(np.count_nonzero(elapsed_s >= 0.010))
    label = "hit" if p95_ms < 2.0 else "miss"
    print(f"shipped_p95_ms={p95_ms:.6f}")
    print(f"target_2ms={label}")
    assert label == "hit"
    assert underruns == 0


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


def _score_stream(gain: OrtNsNet2Gain, mixture: np.ndarray, clean: np.ndarray) -> tuple[float, np.ndarray]:
    gain.reset()
    rendered = render(mixture, StreamProcessor(gain=gain))
    aligned = rendered[ALIGNMENT_LAG_SAMPLES:]
    length = min(len(clean), len(aligned))
    edge = SAMPLES_BEFORE_FIRST_CONTENT
    reference = clean[edge : length - edge]
    estimate = aligned[edge : length - edge]
    return si_sdr_db(reference, estimate), estimate


def test_shipped_session_stays_within_si_sdr(
    tmp_path: pytest.TempPathFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _published_net()
    shipped = ship_hop(module, tmp_path)
    fp32 = OrtNsNet2Gain(open_bound_session(tmp_path / "nsnet2-hop-fp32.onnx"))
    clean, mixture = _harmonic_mixture()
    fp32_score, fp32_clip = _score_stream(fp32, mixture, clean)
    shipped_score, shipped_clip = _score_stream(shipped, mixture, clean)
    spectrum = np.ones(161, dtype=np.complex128)
    gain = shipped(spectrum)
    assert gain.shape == (161,)
    assert gain.dtype == np.float64
    assert bool(np.all(np.isfinite(gain)))
    assert abs(shipped_score - fp32_score) <= 0.3
    captured = capsys.readouterr().out
    assert shipped.model_path.name in {"nsnet2-hop-fp32.onnx", "nsnet2-hop-int8.onnx"}
    if shipped.model_path.name == "nsnet2-hop-fp32.onnx":
        assert "quantization=rejected" in captured
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        assert "tensorrt=skipped" in captured
    model_path = os.environ.get("DNSMOS_ONNX")
    if not model_path:
        return
    from latenvox.metrics import dnsmos_means

    _fp32_sig, _fp32_bak, fp32_ovrl = dnsmos_means([fp32_clip], model_path)
    _shipped_sig, _shipped_bak, shipped_ovrl = dnsmos_means([shipped_clip], model_path)
    assert abs(shipped_ovrl - fp32_ovrl) <= 0.1
