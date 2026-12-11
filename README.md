# Latenvox

Causal streaming speech enhancement at 16 kHz. Each hop is 160 samples (10 ms): sqrt-Hann analysis, a real gain on that frame, then overlap-add. Unprocessed audio is the passthrough (`StreamProcessor` with no gain). Wiener is `DecisionDirectedWiener`. NSNet2 is the causal mask net, shipped as one ONNX Runtime hop.

## Results

Quality scores are mean SI-SDR (dB) and DNSMOS P.835 (SIG, BAK, OVRL) on VoiceBank-DEMAND test speakers p232 and p257, after this stream's delay alignment. This clone has no `checkpoints/nsnet2.pt`, no `VOICEBANK_TEST_NOISY` or `VOICEBANK_TEST_CLEAN`, and no `DNSMOS_ONNX`, so those cells are not measured.

| Condition | SI-SDR (dB) | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| --- | ---: | ---: | ---: | ---: |
| Unprocessed | not measured | not measured | not measured | not measured |
| Wiener | not measured | not measured | not measured | not measured |
| NSNet2 | not measured | not measured | not measured | not measured |

Shipped hop p95: **0.880 ms** (Windows, Python 3.14.5, 2026-12-11).

That value is `duplex_p95_ms=0.880110` from 18,000 `LiveLoop._on_audio` callbacks. The gain is `ship_hop` on a published `NsNet2` (400, 400, 600, 161), torch seed and noise seed `20261201`. This run kept dynamic int8 and skipped TensorRT. The ONNX session alone printed `shipped_p95_ms=0.844510`. The hop budget is 10 ms. The local target is 2 ms. CI skips these host timing tests. The weights are the seeded published net, because `checkpoints/nsnet2.pt` is not in the tree.

Fill the quality cells from a trained checkpoint:

```text
pip install -e ".[dev,train,runtime]"
python -m latenvox.train --eval
```

Set `VOICEBANK_TEST_NOISY`, `VOICEBANK_TEST_CLEAN`, and `DNSMOS_ONNX`, and place the weights at `checkpoints/nsnet2.pt`. `--eval` prints `si_sdr_passthrough_db`, `si_sdr_wiener_db`, `si_sdr_nsnet2_db`, and `dnsmos_{passthrough,wiener,nsnet2}_{sig,bak,ovrl}`. Unprocessed in the table is the passthrough row. The run passes when NSNet2 SI-SDR and DNSMOS BAK beat Wiener, and NSNet2 SIG stays within 0.15 of unprocessed SIG.

Repeat the hop timing with:

```text
python -m pytest tests/test_live_duplex.py::test_duplex_callback_stays_under_10_ms tests/test_onnx_gain.py::test_shipped_hop_p95_is_under_2ms -s
```
