"""Scale-invariant SDR and the optional DNSMOS P.835 scorer."""

from __future__ import annotations

import numpy as np


def si_sdr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Return zero-mean scale-invariant SDR in dB.

    The estimate is projected onto the reference. This function does not shift time.
    """
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    if ref.ndim != 1 or ref.shape != est.shape:
        raise ValueError("reference and estimate must be 1-d and the same length")
    ref = ref - float(np.mean(ref))
    est = est - float(np.mean(est))
    reference_power = float(np.dot(ref, ref))
    if reference_power == 0.0:
        raise ValueError("reference is silent after mean removal")
    scale = float(np.dot(est, ref)) / reference_power
    target = scale * ref
    residual = est - target
    target_power = float(np.dot(target, target))
    residual_power = float(np.dot(residual, residual))
    return 10.0 * float(np.log10(target_power / residual_power))


_INPUT_LENGTH_S = 9.01
_SIG_POLY = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_BAK_POLY = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
_OVRL_POLY = np.poly1d([-0.06766283, 1.11546468, 0.04602535])


def dnsmos_means(clips: list[np.ndarray], model_path: str) -> tuple[float, float, float]:
    """Mean DNSMOS SIG, BAK, and OVRL. onnxruntime is imported on use."""
    import onnxruntime as ort

    from latenvox.config import SAMPLE_RATE

    session = ort.InferenceSession(model_path)
    sig_scores: list[float] = []
    bak_scores: list[float] = []
    ovrl_scores: list[float] = []
    len_samples = int(_INPUT_LENGTH_S * SAMPLE_RATE)
    for audio in clips:
        padded = np.array(audio, dtype=np.float64, copy=True)
        while len(padded) < len_samples:
            padded = np.concatenate((padded, padded))
        num_hops = int(np.floor(len(padded) / SAMPLE_RATE) - _INPUT_LENGTH_S) + 1
        sig_parts: list[float] = []
        bak_parts: list[float] = []
        ovrl_parts: list[float] = []
        for index in range(num_hops):
            start = index * SAMPLE_RATE
            stop = int((index + _INPUT_LENGTH_S) * SAMPLE_RATE)
            segment = padded[start:stop]
            if len(segment) < len_samples:
                continue
            features = segment.astype(np.float32)[np.newaxis, :]
            raw = session.run(None, {"input_1": features})[0][0]
            sig_parts.append(float(_SIG_POLY(raw[0])))
            bak_parts.append(float(_BAK_POLY(raw[1])))
            ovrl_parts.append(float(_OVRL_POLY(raw[2])))
        sig_scores.append(float(np.mean(sig_parts)))
        bak_scores.append(float(np.mean(bak_parts)))
        ovrl_scores.append(float(np.mean(ovrl_parts)))
    return (
        float(np.mean(sig_scores)),
        float(np.mean(bak_scores)),
        float(np.mean(ovrl_scores)),
    )
