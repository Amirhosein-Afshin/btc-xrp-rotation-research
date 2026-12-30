"""Labels: what BTC earned beyond XRP after a trade that could really have been made."""

from __future__ import annotations

import numpy as np
import pandas as pd


def relative_forward_return(btc: pd.Series, xrp: pd.Series, horizon: int, delay: int) -> pd.Series:
    """log(BTC[t+d+H]/BTC[t+d]) - log(XRP[t+d+H]/XRP[t+d]) on bar-open prices.

    Missing where either end has no price. The series must be on a complete grid, so that a shift
    of n rows is always n hours.
    """
    if horizon < 1 or delay < 1:
        raise ValueError("horizon and delay must be at least one bar")
    ratio = np.log(btc) - np.log(xrp)
    return ratio.shift(-(delay + horizon)) - ratio.shift(-delay)
