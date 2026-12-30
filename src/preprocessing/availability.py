"""When a value could first be known, and joins that respect it."""

from __future__ import annotations

import numpy as np
import pandas as pd

HOUR = pd.Timedelta(hours=1)


def onchain_available_at(day, completed_at, min_lag_hours: float, backfill_limit_hours: float):
    """End of the day plus the published delay, but at least min_lag_hours.

    A delay above the limit means the value was computed long afterwards; its real publication
    time is unknown and the minimum lag is used. Accepts single timestamps or Series.
    """
    day_end = day + pd.Timedelta(days=1)
    delay = (completed_at - day_end) / HOUR
    hours = np.where(delay > backfill_limit_hours, min_lag_hours, np.maximum(delay, min_lag_hours))
    if isinstance(day, pd.Series):
        # Round up, so that rounding can never make a value available too early.
        return day_end + pd.to_timedelta(np.ceil(hours * 3600), unit="s")
    return day_end + pd.Timedelta(hours=float(hours))


def asof_join(
    decision_times: pd.DatetimeIndex, events: pd.DataFrame, max_age_hours: float
) -> pd.DataFrame:
    """Latest event known at each decision time.

    events needs the columns time (what the value describes) and available_at. Values whose
    available_at is more than max_age_hours before the decision are returned as missing.
    """
    ordered = events.dropna(subset=["available_at"]).sort_values(["available_at", "time"], kind="stable")
    # A late value must not replace a more recent one that was already published.
    ordered = ordered[ordered["time"] >= ordered["time"].cummax()]
    left = pd.DataFrame({"decision_time": decision_times})
    joined = pd.merge_asof(
        left, ordered, left_on="decision_time", right_on="available_at",
        tolerance=pd.Timedelta(hours=max_age_hours),
    )  # fmt: skip
    return joined.set_index("decision_time")
