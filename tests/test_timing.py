"""Hop time against the 10 ms budget. The 2 ms target is not a gate."""

from __future__ import annotations

import time

import numpy as np

from latenvox import HOP_SAMPLES, StreamProcessor


def test_sixty_second_hop_budget() -> None:
    rng = np.random.default_rng(20261124)
    processor = StreamProcessor()
    hop_count = 6000
    warmup = 10
    elapsed_s = np.empty(hop_count - warmup, dtype=np.float64)
    measured = 0
    for index in range(hop_count):
        block = rng.standard_normal(HOP_SAMPLES).astype(np.float64)
        started = time.perf_counter()
        processor.process_block(block)
        duration_s = time.perf_counter() - started
        if index >= warmup:
            elapsed_s[measured] = duration_s
            measured += 1
    p95_ms = float(np.percentile(elapsed_s, 95) * 1000.0)
    underruns = int(np.count_nonzero(elapsed_s >= 0.010))
    print(f"p95_ms={p95_ms:.6f}")
    assert underruns == 0
