"""Turn consolidated downloads into clean tables. Prices are never altered, filled or removed."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from src.preprocessing.availability import onchain_available_at

HOUR = pd.Timedelta(hours=1)
BAR_FIELDS = ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume"]

# Called as log(rule, series, times, action, reason) for every rule, even if nothing matched.
Log = Callable[[str, str, pd.Series, str, str], None]


def market_panel(bars: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp, log: Log) -> pd.DataFrame:
    """One row per hour from start to end (excluded). Hours without a bar stay empty."""
    grid = pd.date_range(start, end, freq="1h", inclusive="left", name="open_time")
    panel = pd.DataFrame(index=grid)
    tradable = pd.Series(True, index=grid)
    short = pd.Series(False, index=grid)
    for symbol, raw in bars.items():
        frame = raw.set_index("open_time")
        if frame.index.has_duplicates or not frame.index.isin(grid).all():
            raise ValueError(f"{symbol} has duplicated or off-grid bars")
        frame = frame.reindex(grid)
        for field in BAR_FIELDS:
            panel[f"{symbol}_{field}"] = frame[field]
        tradable &= frame["volume"] > 0
        short |= (frame["close_time"] - frame.index) < HOUR - pd.Timedelta(seconds=2)
        after_listing = grid >= raw["open_time"].min()
        absent = pd.Series(grid[after_listing & frame["close"].isna().to_numpy()])
        log("missing bar", symbol, absent, "left empty", "No bar was published; not filled")
        zero = pd.Series(grid[(frame["volume"] == 0).to_numpy()])
        log("zero volume", symbol, zero, "kept, marked not tradable", "Price is the last trade before a halt")
    panel["tradable"] = tradable
    panel["short_bar"] = short
    log("short bar", "any pair", pd.Series(grid[short.to_numpy()]), "kept, marked", "Trading stopped within the hour")
    panel["available_at"] = grid + HOUR
    return panel.reset_index()


def funding(raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": raw["calc_time"].dt.round("8h"),
            "funding_rate": raw["last_funding_rate"],
            "available_at": raw["calc_time"],
        }
    )


def premium(raw: pd.DataFrame, symbol: str, log: Log) -> pd.DataFrame:
    # Early bars count index updates; a bar without any carries no information.
    empty = raw["trades"] == 0
    log("premium bar without updates", symbol, raw.loc[empty, "open_time"], "removed", "No observation in the hour")
    kept = raw[~empty]
    return pd.DataFrame(
        {
            "time": kept["open_time"],
            "premium": kept["close"],
            "available_at": kept["open_time"] + HOUR,
        }
    ).reset_index(drop=True)


def open_interest(raw: pd.DataFrame, symbol: str, lag_minutes: float, jump: float, log: Log) -> pd.DataFrame:
    repeated = raw.duplicated()
    log("exact duplicate row", f"{symbol} open interest", raw.loc[repeated, "create_time"], "removed", "Identical copy")
    frame = raw[~repeated]
    if frame["create_time"].duplicated().any():
        raise ValueError(f"{symbol} open interest has conflicting values for one time")
    invalid = ~(frame["sum_open_interest"] > 0)
    log("zero open interest", f"{symbol} open interest", frame.loc[invalid, "create_time"], "removed", "Impossible value")
    frame = frame[~invalid].reset_index(drop=True)
    recent = frame["sum_open_interest"].rolling(12).median().shift(1)
    jumps = (frame["sum_open_interest"] / recent - 1).abs() > jump
    log("open interest jump", f"{symbol} open interest", frame.loc[jumps, "create_time"], "kept", "May be genuine")
    return pd.DataFrame(
        {
            "time": frame["create_time"],
            "open_interest": frame["sum_open_interest"],
            "available_at": frame["create_time"] + pd.Timedelta(minutes=lag_minutes),
        }
    )


def onchain(
    raw: pd.DataFrame, asset: str, min_lag: float, backfill_limit: float, valid_from: pd.Timestamp, log: Log
) -> pd.DataFrame:
    frame = raw.drop(columns="AssetEODCompletionTime")
    completed = pd.to_datetime(raw["AssetEODCompletionTime"], unit="s", utc=True)
    day_end = raw["time"] + pd.Timedelta(days=1)
    delay = (completed - day_end) / HOUR
    unknown = (delay > backfill_limit) | (completed < valid_from)
    completed = completed.where(~unknown, day_end)
    frame["publication_time_known"] = ~unknown
    frame["available_at"] = onchain_available_at(raw["time"], completed, min_lag, backfill_limit)
    log("publication time unknown", f"{asset} on-chain", raw.loc[unknown, "time"], f"{min_lag:g} h lag assumed", "Computed in a later batch")
    late = ~unknown & (delay > min_lag)
    log("published late", f"{asset} on-chain", raw.loc[late, "time"], "recorded delay used", "Took longer than the minimum lag")
    return frame


def robust_outliers(open_: pd.Series, close: pd.Series, window: int, threshold: float) -> pd.DataFrame:
    """Bars whose return is large against the typical move of the preceding window."""
    returns = np.log(close / open_)
    scale = 1.4826 * returns.abs().rolling(window, min_periods=window // 2).median().shift(1)
    score = returns / scale
    return pd.DataFrame({"log_return": returns, "robust_z": score})[score.abs() > threshold]
