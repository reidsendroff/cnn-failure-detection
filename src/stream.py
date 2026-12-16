"""Label-free window monitors and separate, retrospective alarm evaluation.

The two columns always follow this order: absolute change in mean uncertainty,
then the largest of the ten classwise Kolmogorov-Smirnov distances.
"""

from math import ceil

import numpy as np


def stream_order() -> np.ndarray:
    """Partition all test IDs once. Reuse these rows across every condition."""
    return np.random.default_rng(7801).permutation(10_000).reshape(10, 1000)


def _probabilities(values: np.ndarray) -> np.ndarray:
    p = np.asarray(values, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 10 or len(p) == 0:
        raise ValueError("Expected a nonempty (N, 10) probability matrix")
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-6):
        raise ValueError("Class probabilities must sum to one per image")
    return p


def _max_ks(window: np.ndarray, reference_sorted: np.ndarray) -> float:
    """Exact maximum CDF gap with ties, using one sorted row per class.

    Between consecutive jumps of the window CDF only the reference CDF can
    increase. It suffices to check both sides of every window jump. Comparing
    counts over a common denominator keeps equal KS scores exactly tied.
    """
    w, n = len(window), reference_sorted.shape[1]
    largest = 0
    for current, ref in zip(np.sort(window.T, axis=1), reference_sorted):
        for side in ("left", "right"):
            a = np.searchsorted(current, current, side=side)
            b = np.searchsorted(ref, current, side=side)
            largest = max(largest, np.abs(a * n - b * w).max())
    return float(largest / (w * n))


def window_scores(window: np.ndarray, monitor: dict) -> np.ndarray:
    """Score only the current window against frozen reference statistics."""
    p = _probabilities(window)
    if len(p) != int(monitor["w"]):
        raise ValueError("Window size differs from calibration")
    uncertainty = (1 - p.max(axis=1)).mean()
    gap = abs(uncertainty - monitor["reference_mean"])
    return np.array([gap, _max_ks(p, monitor["reference_sorted"])])


def fit_monitor(
    reference: np.ndarray, calibration: np.ndarray, w: int = 50, alpha: float = 0.05
) -> dict:
    """Fit on two disjoint clean partitions. Save with np.savez(path, **monitor).

    The rank bound applies marginally to one exchangeable future window.
    Measure the probability of any alarm in a full stream separately.
    """
    ref = _probabilities(reference)
    cal = _probabilities(calibration)
    if not isinstance(w, (int, np.integer)) or w <= 0 or len(cal) % w:
        raise ValueError(
            "Calibration requires complete windows of positive integer size"
        )
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    m = len(cal) // w
    rank = ceil((m + 1) * (1 - alpha))
    if rank > m:
        raise ValueError("Too few clean windows to resolve this alpha")
    monitor = {
        "w": w,
        "alpha": alpha,
        "rank": rank,
        "reference_mean": float((1 - ref.max(axis=1)).mean()),
        "reference_sorted": np.sort(ref.T, axis=1),
    }
    scores = np.stack([window_scores(x, monitor) for x in cal.reshape(m, w, 10)])
    monitor["thresholds"] = np.sort(scores, axis=0)[rank - 1]
    return monitor


def replay(probabilities: np.ndarray, monitor: dict) -> tuple[np.ndarray, np.ndarray]:
    """Apply fixed cutoffs to consecutive full windows without consulting labels."""
    p = np.asarray(probabilities)
    w = int(monitor["w"])
    if p.ndim != 2 or p.shape[1] != 10 or not len(p) or len(p) % w:
        raise ValueError("Replay requires full windows of ten-class probabilities")
    scores = np.stack([window_scores(x, monitor) for x in p.reshape(-1, w, 10)])
    return scores, scores > monitor["thresholds"]


def summarize(flags: np.ndarray, w: int) -> dict:
    """Evaluate one method after replay. A miss has no observed delay."""
    flags = np.asarray(flags)
    if w <= 0 or 500 % w or flags.shape != (1000 // w,) or flags.dtype != bool:
        raise ValueError(
            "Expected one boolean per window, aligned to both 500-image halves"
        )
    boundary = 500 // w
    hits = np.flatnonzero(flags[boundary:])
    delay = (int(hits[0]) + 1) * int(w) if len(hits) else None
    return {
        "early": int(flags[:boundary].sum()),
        "delay": delay,
        "hit50": delay is not None and delay <= 50,
        "hit250": delay is not None and delay <= 250,
        "hit500": delay is not None and delay <= 500,
    }
