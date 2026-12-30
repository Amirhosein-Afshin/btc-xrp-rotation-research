"""Tests that respect dependence over time and the number of strategies that were tried."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import kurtosis, norm, rankdata, skew

EULER = 0.5772156649


def resampled_sums(values: np.ndarray, block: int, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Column sums of circular block bootstrap samples, scaled to the original length."""
    values = np.asarray(values, dtype=float).reshape(len(values), -1)
    n, count = len(values), int(np.ceil(len(values) / block))
    total = np.vstack([np.zeros(values.shape[1]), np.cumsum(np.vstack([values, values[:block]]), axis=0)])
    blocks = total[block : block + n] - total[:n]
    out = np.zeros((resamples, values.shape[1]))
    for _ in range(count):
        out += blocks[rng.integers(0, n, resamples)]
    return out * n / (count * block)


def block_test(values: np.ndarray, blocks: list[int], settings: dict, seed: int, null: float = 0.0) -> dict:
    """Mean, an interval for each block length, and the largest two-sided p-value among them."""
    rng, n = np.random.default_rng(seed), len(values)
    means = {b: resampled_sums(values, b, settings["resamples"], rng)[:, 0] / n for b in blocks}
    return _summary(float(np.mean(values)), means, settings, null)


def _summary(estimate: float, draws: dict[int, np.ndarray], settings: dict, null: float) -> dict:
    tail = (1 - settings["confidence"]) / 2 * 100
    intervals = {b: tuple(float(x) for x in np.percentile(d, [tail, 100 - tail])) for b, d in draws.items()}
    p = [
        (1 + np.sum(np.abs(d - estimate) >= abs(estimate - null))) / (len(d) + 1) for d in draws.values()
    ]
    return {"estimate": estimate, "intervals": intervals, "p": float(max(p))}


def regime_difference(values: np.ndarray, high: np.ndarray, blocks: list[int], settings: dict, seed: int) -> dict:
    """Mean of values in the high regime less the mean in the low regime."""
    high, rng = np.asarray(high, dtype=float), np.random.default_rng(seed)
    parts = np.column_stack([values * high, high, values * (1 - high), 1 - high])

    def difference(s: np.ndarray) -> np.ndarray:
        return s[..., 0] / np.maximum(s[..., 1], 1) - s[..., 2] / np.maximum(s[..., 3], 1)

    draws = {b: difference(resampled_sums(parts, b, settings["resamples"], rng)) for b in blocks}
    return _summary(float(difference(parts.sum(axis=0))), draws, settings, 0.0)


def robust_t(values: np.ndarray, lags: int) -> float:
    """t-statistic of the mean with a Newey-West variance."""
    x = np.asarray(values, dtype=float) - np.mean(values)
    n = len(x)
    variance = x @ x / n
    variance += 2 * sum((1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / n for k in range(1, lags + 1))
    return float(np.mean(values) / np.sqrt(variance / n)) if variance > 0 else 0.0


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values."""
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, (len(p_values) - rank) * p))
        adjusted[name] = running
    return {name: adjusted[name] for name in p_values}


def overfitting_probability(growth: np.ndarray, blocks: int) -> float:
    """Share of symmetric splits in which the best strategy of one half is no better than the median
    strategy in the other half. `growth` has one row per day and one column per strategy."""
    size = len(growth) // blocks
    sums = growth[: size * blocks].reshape(blocks, size, -1).sum(axis=1)
    total, count, below = sums.sum(axis=0), growth.shape[1], []
    for chosen in combinations(range(blocks), blocks // 2):
        inside = sums[list(chosen)].sum(axis=0)
        rank = rankdata(total - inside)[int(np.argmax(inside))] / (count + 1)
        below.append(rank <= 0.5)
    return float(np.mean(below))


def reality_check(growth: np.ndarray, block: int, resamples: int, seed: int) -> float:
    """White's p-value for the claim that the best column has a mean above 0."""
    draws = resampled_sums(growth, block, resamples, np.random.default_rng(seed))
    observed = growth.sum(axis=0)
    return float((1 + np.sum((draws - observed).max(axis=1) >= observed.max())) / (resamples + 1))


def deflated_sharpe(daily: np.ndarray, trial_variance: float, trials: int) -> float:
    """Probability that the true Sharpe ratio exceeds what the best of `trials` useless ones would show."""
    sharpe = float(np.mean(daily) / np.std(daily, ddof=1))
    luck = np.sqrt(trial_variance) * (
        (1 - EULER) * norm.ppf(1 - 1 / trials) + EULER * norm.ppf(1 - 1 / (trials * np.e))
    )
    spread = 1 - skew(daily) * sharpe + (kurtosis(daily, fisher=False) - 1) / 4 * sharpe**2
    return float(norm.cdf((sharpe - luck) * np.sqrt(len(daily) - 1) / np.sqrt(spread)))
