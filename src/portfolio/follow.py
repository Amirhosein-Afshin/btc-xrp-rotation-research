"""Backtest a forecaster whose inputs include its own position."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.portfolio.decision import NEUTRAL, decide
from src.portfolio.simulator import Result, Venue, last_tradable, simulate
from src.portfolio.state import StateTracker


def signals_from_forecaster(
    venue: Venue,
    forecast: Callable[[int, tuple[float, ...]], float],
    settings: dict,
    buy_hurdle_bps: float,
    sell_hurdle_bps: float,
    min_holding_bars: int = 0,
) -> np.ndarray:
    """Ask for a forecast at every close, given the state that the earlier decisions produced.

    `forecast` returns an expected log return, or nan when no forecast is possible. Only signals that
    lead to a trade are returned, so replaying them reproduces the same path.
    """
    n, last = len(venue.index), last_tradable(venue)
    tracker = StateTracker(venue, settings)
    signals = np.full(n, NEUTRAL, dtype=object)
    in_btc, earliest, pending = False, 0, {}
    for t in range(n):
        in_btc = pending.pop(t, in_btc)
        state = tracker.step(in_btc)
        execution = t + venue.delay
        if execution >= last:
            break
        if pending or execution < earliest or not venue.tradable[execution]:
            continue
        signal = decide("BTC" if in_btc else "XRP", forecast(t, state) * 1e4, buy_hurdle_bps, sell_hurdle_bps)
        if signal != NEUTRAL:
            signals[t] = signal
            pending[execution] = signal == "BUY"
            earliest = execution + min_holding_bars
    return signals


def backtest(
    venue: Venue, forecast: Callable, settings: dict, buy_hurdle_bps: float, sell_hurdle_bps: float,
    initial_xrp: float, min_holding_bars: int = 0,
) -> Result:  # fmt: skip
    signals = signals_from_forecaster(venue, forecast, settings, buy_hurdle_bps, sell_hurdle_bps, min_holding_bars)
    return simulate(venue, signals, initial_xrp, min_holding_bars)
