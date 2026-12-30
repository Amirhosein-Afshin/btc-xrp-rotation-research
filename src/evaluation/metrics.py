"""Performance measured in XRP."""

from __future__ import annotations

import math

import numpy as np

from src.portfolio.simulator import Result


def performance(result: Result, xrp_usd: float, annualization_days: int = 365) -> dict[str, float]:
    """Summary of one simulation. Turnover counts one full rotation as 1."""
    equity, trades = result.equity, result.trades
    start = float(result.ledger["xrp_before"].iloc[0]) if len(result.ledger) else float(equity.iloc[0])
    final = float(result.final.xrp)
    path = np.concatenate([[start], equity.to_numpy()])
    daily = np.concatenate([[start], equity.resample("1D").last().to_numpy()])
    returns = daily[1:] / daily[:-1] - 1
    downside = math.sqrt(np.mean(np.minimum(returns, 0) ** 2))
    scale = math.sqrt(annualization_days)
    traded = 0.0
    if len(trades):
        wealth = trades["wealth_before_xrp"].to_numpy()
        moved = result.ledger[result.ledger["leg"] == 1]
        # Share of wealth given up by the first order of each trade.
        sold = [
            (float(r.xrp_before - r.xrp_after) if r.xrp_before > r.xrp_after else _btc_in_xrp(r, w))
            for r, w in zip(moved.itertuples(), wealth)
        ]
        traded = float(np.sum(np.array(sold) / wealth))
    in_btc = result.in_btc.to_numpy()
    rebalances = len(trades)
    return {
        "final_xrp": final,
        "log_growth": math.log(final / start),
        "xrp_return": final / start - 1,
        "usd_value": final * xrp_usd,
        "max_drawdown_xrp": float((1 - path / np.maximum.accumulate(path)).max()),
        "rebalances": rebalances,
        "turnover": traded,
        "average_holding_period": len(equity) / (rebalances + 1),
        "time_in_btc": float(in_btc.mean()),
        "total_costs": float(trades["cost_xrp"].sum()),
        "sharpe_xrp": _ratio(returns.mean(), returns.std(ddof=1)) * scale,
        "sortino_xrp": _ratio(returns.mean(), downside) * scale,
    }


def _btc_in_xrp(row: object, wealth: float) -> float:
    """Value of the BTC sold, from wealth before the trade less what was held in XRP and USDT."""
    held_btc = float(row.btc_before)
    others = float(row.xrp_before)
    return (wealth - others) * float(row.btc_before - row.btc_after) / held_btc


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0
