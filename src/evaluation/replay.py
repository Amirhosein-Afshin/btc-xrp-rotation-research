"""Repeat recorded trades under other conditions, and split their result by holding period."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.portfolio.benchmarks import btc_spells, spell_growth
from src.portfolio.simulator import Result, Venue, simulate


def holding_periods(result: Result) -> tuple[np.ndarray, np.ndarray]:
    """Bars at which BTC was bought and sold. Both are empty if nothing was traded."""
    entries, exits = btc_spells(result)
    return entries.astype(int), exits.astype(int)


def replay(venue: Venue, trades: list[dict], initial_xrp: float) -> Result:
    """Repeat recorded trades at the costs of this venue."""
    signals = np.full(len(venue.index), "NEUTRAL", dtype=object)
    position = {str(t): i for i, t in enumerate(venue.index)}
    for t in trades:
        signals[position[t["executed_at"]] - venue.delay] = "BUY" if t["to"] == "BTC" else "SELL"
    return simulate(venue, signals, initial_xrp)


def spell_gains(venue: Venue, result: Result) -> pd.DataFrame:
    """Log growth of each period spent in BTC, after its own costs."""
    entries, exits = holding_periods(result)
    gains = [float(spell_growth(venue, np.array([a]), np.array([b]))) for a, b in zip(entries, exits)]
    return pd.DataFrame({"entered": venue.index[entries], "left": venue.index[exits], "log_growth": gains})
