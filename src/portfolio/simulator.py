"""Turn signals into trades and an equity curve, using only what could be known and executed."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd

from src.portfolio import engine
from src.portfolio.engine import Portfolio
from src.portfolio.ledger import ledger_rows


@dataclass(frozen=True)
class Venue:
    """Prices, costs and rules needed to trade. All arrays share one complete hourly index."""

    index: pd.DatetimeIndex
    btc_open: np.ndarray
    xrp_open: np.ndarray
    direct_open: np.ndarray
    btc_close: np.ndarray
    xrp_close: np.ndarray
    tradable: np.ndarray
    costs: dict
    filters: dict | None
    delay: int

    def between(self, start: int, stop: int) -> Venue:
        arrays = ("index", "btc_open", "xrp_open", "direct_open", "btc_close", "xrp_close", "tradable")
        parts = {name: getattr(self, name)[start:stop] for name in arrays}
        return Venue(**parts, costs=self.costs, filters=self.filters, delay=self.delay)

    def prices(self, i: int) -> dict[str, Decimal]:
        def exact(value: float) -> Decimal:
            return Decimal(repr(float(value)))

        return {
            "btc_price": exact(self.btc_open[i]),
            "xrp_price": exact(self.xrp_open[i]),
            "direct_price": exact(self.direct_open[i]),
        }


@dataclass(frozen=True)
class Result:
    equity: pd.Series  # XRP value at each close; the last value is the balance after converting to XRP
    in_btc: pd.Series  # share of wealth in BTC at each close, before the final conversion
    ledger: pd.DataFrame
    trades: pd.DataFrame
    final: Portfolio


def venue_from_market(market: pd.DataFrame, cfg: dict, route: str | None = None, multiplier: float = 1.0) -> Venue:
    frame = market.set_index("open_time")
    backtest = cfg["backtest"]
    return Venue(
        index=frame.index,
        btc_open=frame["BTCUSDT_open"].to_numpy(),
        xrp_open=frame["XRPUSDT_open"].to_numpy(),
        direct_open=frame["XRPBTC_open"].to_numpy(),
        btc_close=frame["BTCUSDT_close"].to_numpy(),
        xrp_close=frame["XRPUSDT_close"].to_numpy(),
        tradable=frame["tradable"].to_numpy(dtype=bool),
        costs=engine.costs_from_config(backtest, route, multiplier),
        filters=engine.filters_from_config(backtest),
        delay=backtest["execution"]["signal_delay_bars"],
    )


class _Book:
    """Collects balances and fills while a simulation runs."""

    def __init__(self, venue: Venue, initial_xrp: float) -> None:
        self.venue = venue
        self.portfolio = Portfolio(xrp=Decimal(str(initial_xrp)), btc=Decimal(0))
        self.changes = [(0, self.portfolio)]
        self.rows: list[dict] = []
        self.trades: list[dict] = []

    def record(self, after: Portfolio, fill: engine.Fill | None, decided: int, executed: int, reason: str) -> bool:
        if fill is None:
            return False
        index = self.venue.index
        self.portfolio = after
        self.changes.append((executed, after))
        self.rows += ledger_rows(fill, index[decided], index[executed], reason)
        prices = self.venue.prices(executed)
        self.trades.append(
            {
                "decided_at": index[decided], "executed_at": index[executed], "bar": executed, "reason": reason,
                "to": engine.holding(after, prices["btc_price"], prices["xrp_price"]),
                "wealth_before_xrp": float(fill.before.value_xrp(prices["btc_price"], prices["xrp_price"])),
                "cost_xrp": float(fill.cost_xrp),
            }
        )  # fmt: skip
        return True

    def rotate(self, signal: str, decided: int, executed: int, reason: str) -> bool:
        venue = self.venue
        prices = venue.prices(executed)
        after, fill = engine.rotate(self.portfolio, signal, costs=venue.costs, filters=venue.filters, **prices)
        return self.record(after, fill, decided, executed, reason)

    def finish(self, last: int) -> Result:
        """Convert to XRP at the last tradable open, then mark every close."""
        venue, n = self.venue, len(self.venue.index)
        held = {a: np.empty(n) for a in ("xrp", "btc", "usdt")}
        for (start, state), stop in zip(self.changes, [c[0] for c in self.changes[1:]] + [n]):
            for asset, values in held.items():
                values[start:stop] = float(getattr(state, asset))
        closes = pd.DataFrame({"b": venue.btc_close, "x": venue.xrp_close}, index=venue.index)
        opening = [venue.btc_open[0], venue.xrp_open[0]]
        closes.iloc[0] = closes.iloc[0].fillna(pd.Series(opening, index=["b", "x"]))
        closes = closes.ffill()
        in_btc = held["btc"] * closes["b"] / closes["x"]
        equity = held["xrp"] + in_btc + held["usdt"] / closes["x"]
        share = in_btc / equity
        after, fill = engine.exchange(
            self.portfolio, "SELL", self.portfolio.btc, costs=venue.costs, filters=venue.filters, **venue.prices(last)
        )
        self.record(after, fill, last, last, "final conversion to XRP")
        # Only XRP counts at the end. Remainders too small to sell are worth a few dollars at most.
        equity.iloc[last:] = float(self.portfolio.xrp)
        columns = ["decided_at", "executed_at", "bar", "reason", "to", "wealth_before_xrp", "cost_xrp"]
        trades = pd.DataFrame(self.trades, columns=columns)
        return Result(equity.rename("equity_xrp"), share.rename("btc_share"), pd.DataFrame(self.rows), trades, self.portfolio)


def last_tradable(venue: Venue) -> int:
    usable = np.flatnonzero(venue.tradable)
    if len(usable) < 2:
        raise ValueError("No tradable hours in this period")
    return int(usable[-1])


def simulate(venue: Venue, signals: np.ndarray, initial_xrp: float, min_holding_bars: int = 0) -> Result:
    """Follow BUY and SELL signals. signals[t] is decided at the close of bar t.

    A trade happens at the open `delay` bars later. If that hour is not tradable the decision is
    dropped, and the next hour decides again from newer data. The period ends in XRP.
    """
    if len(signals) != len(venue.index):
        raise ValueError("One signal per bar is required")
    book, last = _Book(venue, initial_xrp), last_tradable(venue)
    in_btc, earliest = False, 0
    for t in np.flatnonzero(np.asarray(signals) != "NEUTRAL"):
        execution = int(t) + venue.delay
        if execution >= last:
            break
        if (signals[t] == "BUY") == in_btc or execution < earliest or not venue.tradable[execution]:
            continue
        if book.rotate(signals[t], int(t), execution, "signal"):
            in_btc = not in_btc
            earliest = execution + min_holding_bars
    return book.finish(last)


def simulate_balanced(venue: Venue, initial_xrp: float, target: float = 0.5) -> Result:
    """Keep a fixed share in BTC, restored at the first tradable hour of every month."""
    book, last = _Book(venue, initial_xrp), last_tradable(venue)
    tradable = pd.Series(np.flatnonzero(venue.tradable))
    tradable = tradable[(tradable >= venue.delay) & (tradable < last)]
    when = venue.index[tradable]
    for i in tradable.groupby([when.year, when.month]).first():
        prices, now = venue.prices(i), book.portfolio
        wealth = now.value_xrp(prices["btc_price"], prices["xrp_price"])
        ratio = prices["btc_price"] / prices["xrp_price"]
        excess = wealth * Decimal(str(target)) - now.btc * ratio
        signal, amount = ("BUY", min(excess, now.xrp)) if excess > 0 else ("SELL", -excess / ratio)
        after, fill = engine.exchange(now, signal, amount, costs=venue.costs, filters=venue.filters, **prices)
        book.record(after, fill, i - venue.delay, i, "monthly rebalance")
    return book.finish(last)
