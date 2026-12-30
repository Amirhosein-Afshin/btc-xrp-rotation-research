"""One row per order, enough to rebuild every balance without the engine."""

from __future__ import annotations

from decimal import Decimal

import pandas as pd

from src.portfolio.engine import ASSETS, Fill


def ledger_rows(fill: Fill, decided_at: object, executed_at: object, reason: str) -> list[dict]:
    rows = []
    for number, leg in enumerate(fill.legs, start=1):
        rows.append(
            {
                "decided_at": decided_at, "executed_at": executed_at, "reason": reason, "leg": number,
                "market": leg.market, "side": leg.side, "quantity": leg.quantity,
                "reference_price": leg.reference_price, "fill_price": leg.fill_price, "fee": leg.fee,
                "fee_asset": leg.fee_asset, "spread_cost": leg.spread_cost, "slippage_cost": leg.slippage_cost,
                **{f"{a}_before": getattr(fill.before, a) for a in ("xrp", "btc", "usdt")},
                **{f"{a}_after": getattr(fill.after, a) for a in ("xrp", "btc", "usdt")},
            }
        )  # fmt: skip
    return rows


def replay(ledger: pd.DataFrame, initial: dict[str, Decimal]) -> dict[str, Decimal]:
    """Rebuild final balances from quantities, prices and fees only."""
    balance = {"xrp": Decimal(0), "btc": Decimal(0), "usdt": Decimal(0)} | initial
    for row in ledger.itertuples(index=False):
        base, quote = ASSETS[row.market]
        sign = -1 if row.side == "SELL" else 1
        balance[base] += sign * row.quantity
        balance[quote] -= sign * row.quantity * row.fill_price
        balance[row.fee_asset] -= row.fee
    return balance
