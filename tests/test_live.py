"""LiveLoop configuration. This test does not open a device."""

from __future__ import annotations

import numpy as np

from latenvox import (
    HOP_SAMPLES,
    SAMPLE_RATE,
    LiveLoop,
    StreamProcessor,
)


def test_close_unfreezes_the_runtime_heap() -> None:
    """Closing the loop releases the heap frozen for the hop budget."""
    import gc

    gc.collect()
    gc.freeze()
    assert gc.get_freeze_count() > 0

    class _HeapGain:
        def __call__(self, spectrum: np.ndarray) -> np.ndarray:
            return np.ones(spectrum.shape, dtype=np.float64)

        def release_heap(self) -> None:
            gc.unfreeze()

    loop = LiveLoop(StreamProcessor(gain=_HeapGain()))
    try:
        loop.close()
        assert gc.get_freeze_count() == 0
    finally:
        gc.unfreeze()


def test_liveloop_construction_uses_stream_contract() -> None:
    loop = LiveLoop()
    assert loop.sample_rate == SAMPLE_RATE == 16000
    assert loop.block_size == HOP_SAMPLES == 160
    assert loop.channels == 1
    assert loop.device_dtype == np.dtype("float32")
    assert isinstance(loop.processor, StreamProcessor)
