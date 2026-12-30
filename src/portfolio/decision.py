"""The trading rule: act only if the forecast exceeds cost plus margin."""

from __future__ import annotations

import numpy as np

BUY, SELL, NEUTRAL = "BUY", "SELL", "NEUTRAL"


def hurdle_bps(one_way_cost_bps: float, cost_multiple: float, margin_bps: float) -> float:
    return cost_multiple * one_way_cost_bps + margin_bps


def decide(holding: str, forecast_bps: float, buy_hurdle_bps: float, sell_hurdle_bps: float) -> str:
    if holding == "XRP" and forecast_bps > buy_hurdle_bps:
        return BUY
    if holding == "BTC" and forecast_bps < -sell_hurdle_bps:
        return SELL
    return NEUTRAL


def signals_from_forecast(forecast_bps: np.ndarray, buy_hurdle_bps: float, sell_hurdle_bps: float) -> np.ndarray:
    """The same rule for a whole series. A signal for the asset already held has no effect later.

    Missing forecasts are neutral.
    """
    forecast = np.asarray(forecast_bps, dtype=float)
    return np.select([forecast > buy_hurdle_bps, forecast < -sell_hurdle_bps], [BUY, SELL], NEUTRAL)
