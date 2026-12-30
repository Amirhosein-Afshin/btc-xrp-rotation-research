"""Intervals for means of dependent observations."""

from __future__ import annotations

import numpy as np


def block_interval(
    values: np.ndarray, block: int, resamples: int, confidence: float, rng: np.random.Generator
) -> tuple[float, float]:
    """Circular block bootstrap interval for the mean."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    count = int(np.ceil(n / block))
    wrapped = np.concatenate([[0.0], np.cumsum(np.concatenate([values, values[:block]]))])
    block_sums = wrapped[block : block + n] - wrapped[:n]
    means = block_sums[rng.integers(0, n, (resamples, count))].sum(axis=1) / (count * block)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)
