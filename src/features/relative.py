"""Market features. BTC is b, XRP is x, and every window ends at the current bar."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def log_change(price: pd.Series, n: int) -> pd.Series:
    logs = np.log(price)
    return logs - logs.shift(n)


def relative_return(btc: pd.Series, xrp: pd.Series) -> pd.Series:
    return log_change(btc, 1) - log_change(xrp, 1)


class Windows:
    """Rolling statistics that need a minimum share of observed values."""

    def __init__(self, coverage: float) -> None:
        self.coverage = coverage

    def over(self, series: pd.Series, n: int):
        return series.rolling(n, min_periods=math.ceil(self.coverage * n))


def relative_return_zscore(b: pd.Series, x: pd.Series, n: int, w: Windows) -> pd.Series:
    q = relative_return(b, x)
    return (q - w.over(q, n).mean()) / w.over(q, n).std()


def relative_drawdown(b: pd.Series, x: pd.Series, n: int, w: Windows) -> pd.Series:
    r = np.log(b / x)
    return r - w.over(r, n).max()


def realized_vol(price: pd.Series, n: int, w: Windows) -> pd.Series:
    return w.over(log_change(price, 1), n).std()


def vol_ratio(b: pd.Series, x: pd.Series, n: int, w: Windows) -> pd.Series:
    return np.log(realized_vol(b, n, w) / realized_vol(x, n, w))


def downside_vol(price: pd.Series, n: int, w: Windows) -> pd.Series:
    """Root mean square of negative returns, counting positive returns as zero."""
    return np.sqrt(w.over(log_change(price, 1).clip(upper=0) ** 2, n).mean().clip(lower=0))


def rolling_correlation(b: pd.Series, x: pd.Series, n: int, w: Windows) -> pd.Series:
    rb, rx = log_change(b, 1), log_change(x, 1)
    both = rb.notna() & rx.notna()
    return w.over(rb.where(both), n).corr(rx.where(both)).clip(-1, 1)


def trend_efficiency(b: pd.Series, x: pd.Series, n: int, w: Windows) -> pd.Series:
    """Net relative move over the total distance travelled: 1 is a straight line, 0 is pure noise."""
    q = relative_return(b, x)
    return w.over(q, n).sum().abs() / w.over(q.abs(), n).sum()


def rolling_beta(b: pd.Series, x: pd.Series, n: int, w: Windows) -> pd.Series:
    """Slope of XRP returns on BTC returns, from pairwise complete hours."""
    rb, rx = log_change(b, 1), log_change(x, 1)
    both = rb.notna() & rx.notna()
    rb, rx = rb.where(both), rx.where(both)
    covariance = w.over(rb * rx, n).mean() - w.over(rb, n).mean() * w.over(rx, n).mean()
    variance = w.over(rb * rb, n).mean() - w.over(rb, n).mean() ** 2
    return covariance / variance


def residual_zscore(b: pd.Series, x: pd.Series, n: int, w: Windows) -> pd.Series:
    """Sum of XRP-specific returns over the window, in units of its expected random size.

    Each residual uses the beta known one bar earlier.
    """
    residual = log_change(x, 1) - rolling_beta(b, x, n, w).shift(1) * log_change(b, 1)
    window = w.over(residual, n)
    return window.sum() / (window.std() * np.sqrt(window.count()))


def relative_volume(vb: pd.Series, vx: pd.Series, n: int, baseline: int, w: Windows) -> pd.Series:
    def surge(volume: pd.Series) -> pd.Series:
        return np.log(w.over(volume, n).mean() / w.over(volume, baseline).mean())

    return surge(vb) - surge(vx)


def taker_imbalance(volume: pd.Series, taker_buy: pd.Series, n: int, w: Windows) -> pd.Series:
    """Between -1 (all taker volume sells) and +1 (all buys)."""
    return 2 * w.over(taker_buy, n).sum() / w.over(volume, n).sum() - 1
