"""How candidates are compared. The same score is used on inner and on outer folds."""

from __future__ import annotations

from typing import Any

import numpy as np


def score(folds: list[dict[str, float]], selection: dict[str, Any]) -> dict[str, Any]:
    """Median growth, less penalties for the worst drawdown and for growth that varies by fold."""
    growth = np.array([f["log_growth"] for f in folds])
    drawdown = max(f["max_drawdown_xrp"] for f in folds)
    trades = min(f["rebalances"] for f in folds)
    penalties, limits = selection["penalties"], selection["constraints"]
    value = np.median(growth) - penalties["max_drawdown_xrp"] * drawdown - penalties["fold_dispersion"] * growth.std()
    feasible = drawdown <= limits["max_drawdown_xrp"] and trades >= limits["min_trades_per_fold"]
    return {"score": float(value), "feasible": bool(feasible), "median_growth": float(np.median(growth))}


def choose(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Best feasible entry. If none is feasible, the best of all, which is often one that hardly trades."""
    if not scored:
        raise ValueError("No completed trial to choose from")
    return max(scored, key=lambda s: (s["feasible"], s["score"]))
