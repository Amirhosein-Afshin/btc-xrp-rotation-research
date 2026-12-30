"""Coverage and trading-cost measurements on downloaded data."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


def coverage(times: pd.Series, step: str, end: datetime) -> dict[str, object]:
    """Compare timestamps with a regular grid from the first observation to end (excluded).

    Times are rounded to the grid, because some feeds stamp events a few milliseconds late.
    """
    rounded = times.dt.round(step)
    expected = pd.date_range(rounded.min(), end, freq=step, inclusive="left")
    missing = expected.difference(pd.DatetimeIndex(rounded.unique()))
    gap_starts = missing[~(missing - pd.Timedelta(step)).isin(missing)]
    return {
        "start_utc": times.min(),
        "end_utc": times.max(),
        "row_count": len(times),
        "duplicates": int(rounded.duplicated().sum()),
        "expected": len(expected),
        "missing": len(missing),
        "gaps": len(gap_starts),
        "longest_gap": _longest_run(missing, step),
        "completeness": 1 - len(missing) / len(expected),
    }


def _longest_run(missing: pd.DatetimeIndex, step: str) -> int:
    if missing.empty:
        return 0
    new_run = pd.Series(missing).diff() != pd.Timedelta(step)
    return int(new_run.cumsum().value_counts().max())


def effective_spread_bps(trades: pd.DataFrame, max_seconds: float) -> pd.Series:
    """Spread implied by consecutive trades on opposite sides of the book.

    A trade whose buyer is the maker hits the bid; otherwise it lifts the ask. The price may move
    between the two trades, so single values are noisy and can be negative.
    """
    side_changed = trades["buyer_is_maker"] != trades["buyer_is_maker"].shift()
    close_in_time = trades["time"].diff() <= pd.Timedelta(seconds=max_seconds)
    previous = trades["price"].shift()
    ask = trades["price"].where(~trades["buyer_is_maker"], previous)
    bid = trades["price"].where(trades["buyer_is_maker"], previous)
    spread = (ask - bid) / ((ask + bid) / 2) * 1e4
    return spread[side_changed & close_in_time & previous.notna()]
