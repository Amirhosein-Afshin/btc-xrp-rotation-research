"""Reference strategies. Each uses the same venue, costs and final conversion as a model would."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.relative import Windows, log_change
from src.portfolio.simulator import Result, Venue


def hold_xrp_signals(n: int) -> np.ndarray:
    return np.full(n, "NEUTRAL")


def hold_btc_signals(n: int) -> np.ndarray:
    return np.full(n, "BUY")


def _follow(indicator: pd.Series) -> np.ndarray:
    return np.select([indicator > 0, indicator < 0], ["BUY", "SELL"], "NEUTRAL")


def momentum_signals(btc_close: pd.Series, xrp_close: pd.Series, lookback: int) -> np.ndarray:
    """Hold whichever asset rose more over the lookback."""
    return _follow(log_change(btc_close / xrp_close, lookback))


def moving_average_signals(
    btc_close: pd.Series, xrp_close: pd.Series, lookback: int, coverage: float
) -> np.ndarray:
    """Hold BTC while BTC/XRP is above its own average."""
    ratio = btc_close / xrp_close
    return _follow(ratio - Windows(coverage).over(ratio, lookback).mean())


def log_costs(costs: dict) -> tuple[float, float]:
    """Log wealth lost by one full rotation, as (buying BTC, selling BTC)."""
    c = {market: {k: float(v) for k, v in leg.items()} for market, leg in costs.items()}

    def sell(leg: dict) -> float:
        return np.log((1 - leg["half_spread"] - leg["slippage"]) * (1 - leg["fee"]))

    def buy(leg: dict) -> float:
        return np.log((1 - leg["fee"]) / (1 + leg["half_spread"] + leg["slippage"]))

    if "XRPBTC" in c:
        return -sell(c["XRPBTC"]), -buy(c["XRPBTC"])
    return -(sell(c["XRP"]) + buy(c["BTC"])), -(sell(c["BTC"]) + buy(c["XRP"]))


def btc_spells(result: Result) -> tuple[np.ndarray, np.ndarray]:
    """Bars at which full-rotation trades entered and left BTC."""
    entries = result.trades.loc[result.trades["to"] == "BTC", "bar"].to_numpy()
    exits = result.trades.loc[result.trades["to"] == "XRP", "bar"].to_numpy()
    return entries, exits


def spell_growth(venue: Venue, entries: np.ndarray, exits: np.ndarray) -> np.ndarray:
    """Log growth in XRP from holding BTC between the given bars. Works on arrays of any shape.

    A trade that falls into a halt happens at the next tradable open. Lot rounding is ignored.
    """
    if "XRPBTC" in venue.costs:
        log_ratio = pd.Series(-np.log(venue.direct_open))
    else:
        log_ratio = pd.Series(np.log(venue.btc_open / venue.xrp_open))
    log_ratio = log_ratio.where(venue.tradable).bfill().ffill().to_numpy()
    buy, sell = log_costs(venue.costs)
    return (log_ratio[exits] - log_ratio[entries] - buy - sell).sum(axis=-1)


def random_timing(
    venue: Venue, entries: np.ndarray, exits: np.ndarray, simulations: int, rng: np.random.Generator
) -> np.ndarray:
    """Log growth of random strategies with the same number of trades and hours in BTC."""
    count = len(entries)
    if count == 0:
        return np.zeros(simulations)
    lengths = exits - entries
    last = int(np.flatnonzero(venue.tradable)[-1])
    # Bars left for XRP, after keeping one between consecutive spells.
    free = last - venue.delay - int(lengths.sum()) - (count - 1)
    if free < 0:
        raise ValueError("The spells do not fit into the period")
    cuts = np.sort(rng.integers(0, free + 1, size=(simulations, count)), axis=1)
    shuffled = rng.permuted(np.tile(lengths, (simulations, 1)), axis=1)
    elapsed = np.cumsum(shuffled, axis=1) - shuffled
    starts = venue.delay + cuts + np.arange(count) + elapsed
    return spell_growth(venue, starts, starts + shuffled)
