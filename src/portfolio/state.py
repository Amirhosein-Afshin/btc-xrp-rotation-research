"""Inputs that describe our own position. They use closes up to the current bar and past trades only.

holding_btc        1 while BTC is held, 0 while XRP is held
time_since_trade   log(1 + bars since the last trade), capped
gain_since_entry   how far the asset held has beaten the other one since the last trade
wealth_drawdown    fall of wealth in XRP from its recent peak, after costs
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from src.portfolio.benchmarks import log_costs
from src.portfolio.simulator import Venue

STATE_COLUMNS = ["holding_btc", "time_since_trade", "gain_since_entry", "wealth_drawdown"]


class StateTracker:
    """Follows one position bar by bar. Backtests and training both use this class."""

    def __init__(self, venue: Venue, settings: dict) -> None:
        closes = pd.Series(np.log(venue.btc_close / venue.xrp_close))
        opens = pd.Series(np.log(venue.btc_open / venue.xrp_open))
        # In an hour without a bar the last known ratio still applies.
        opens = opens.fillna(closes.ffill().shift(1)).bfill()
        self.close = closes.fillna(opens).to_numpy()
        self.open = opens.to_numpy()
        self.buy_cost, self.sell_cost = log_costs(venue.costs)
        self.cap, self.window = settings["max_bars_since_trade"], settings["drawdown_window_bars"]
        self.bar, self.in_btc, self.entry_bar = -1, False, 0
        self.entry_ratio, self.wealth = self.open[0], 0.0
        self.peaks: deque[tuple[int, float]] = deque()  # decreasing wealth, for a rolling maximum

    def step(self, in_btc: bool) -> tuple[float, float, float, float]:
        """Advance to the next close. `in_btc` is the asset held since that bar's open."""
        self.bar += 1
        t = self.bar
        if self.in_btc and t > 0:
            self.wealth += self.open[t] - self.close[t - 1]
        if in_btc != self.in_btc:
            self.wealth -= self.buy_cost if in_btc else self.sell_cost
            self.in_btc, self.entry_bar, self.entry_ratio = in_btc, t, self.open[t]
        if self.in_btc:
            self.wealth += self.close[t] - self.open[t]
        while self.peaks and self.peaks[-1][1] <= self.wealth:
            self.peaks.pop()
        self.peaks.append((t, self.wealth))
        if self.peaks[0][0] <= t - self.window:
            self.peaks.popleft()
        move = self.close[t] - self.entry_ratio
        return (
            float(self.in_btc),
            float(np.log1p(min(t - self.entry_bar, self.cap))),
            float(move if self.in_btc else -move),
            float(self.wealth - self.peaks[0][1]),
        )


def state_path(venue: Venue, positions: np.ndarray, settings: dict) -> pd.DataFrame:
    """State at every close for a given history of positions (True while holding BTC)."""
    tracker = StateTracker(venue, settings)
    return pd.DataFrame([tracker.step(bool(p)) for p in positions], columns=STATE_COLUMNS, index=venue.index)


def random_positions(venue: Venue, settings: dict, rng: np.random.Generator) -> np.ndarray:
    """A position history that knows nothing about prices, used to train on every kind of state."""
    low, high = settings["mean_holding_bars"]
    switch = 1 / np.exp(rng.uniform(np.log(low), np.log(high)))
    flips = (rng.random(len(venue.index)) < switch) & venue.tradable
    flips[: venue.delay] = False
    return np.cumsum(flips) % 2 == 1
