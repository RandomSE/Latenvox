"""Helpers for the streaming contract tests."""

from __future__ import annotations

import numpy as np

from latenvox import HOP_SAMPLES, StreamProcessor


def process_hops(
    samples: np.ndarray,
    processor: StreamProcessor | None = None,
) -> list[np.ndarray]:
    """Run each hop through one processor. Each hop is an owned copy.

    The default processor is a new passthrough ``StreamProcessor``.
    """
    if samples.dtype != np.float64:
        raise TypeError("samples must be float64")
    if samples.ndim != 1 or len(samples) % HOP_SAMPLES != 0:
        raise ValueError("samples must be a 1-d multiple of the hop")
    if processor is None:
        processor = StreamProcessor()
    rendered: list[np.ndarray] = []
    for start in range(0, len(samples), HOP_SAMPLES):
        hop = np.array(samples[start : start + HOP_SAMPLES], dtype=np.float64, copy=True)
        rendered.append(np.array(processor.process_block(hop), dtype=np.float64, copy=True))
    return rendered


def render(
    samples: np.ndarray,
    processor: StreamProcessor | None = None,
) -> np.ndarray:
    """Concatenate hop outputs for one-shot signals."""
    return np.concatenate(process_hops(samples, processor))
