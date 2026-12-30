"""Balances and trades in exact decimal arithmetic.

Fees are taken from what a trade delivers, as on the exchange: USDT when selling for USDT, the coin
when buying it. Balances only ever change through settle(), one leg at a time.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import ROUND_DOWN, Decimal

ZERO, ONE = Decimal(0), Decimal(1)
ASSETS = {"BTCUSDT": ("btc", "usdt"), "XRPUSDT": ("xrp", "usdt"), "XRPBTC": ("xrp", "btc")}
Costs = Mapping[str, Mapping[str, Decimal]]
Filters = Mapping[str, Mapping[str, Decimal]]


@dataclass(frozen=True)
class Portfolio:
    xrp: Decimal
    btc: Decimal
    usdt: Decimal = ZERO

    def value_xrp(self, btc_price: Decimal, xrp_price: Decimal) -> Decimal:
        """Worth in XRP at the given prices, before any cost of converting."""
        return self.xrp + (self.btc * btc_price + self.usdt) / xrp_price


@dataclass(frozen=True)
class Leg:
    """One order. Fee is in the asset received; spread and slippage cost are in the quote asset."""

    market: str
    side: str
    quantity: Decimal
    reference_price: Decimal
    fill_price: Decimal
    fee: Decimal
    fee_asset: str
    spread_cost: Decimal
    slippage_cost: Decimal


@dataclass(frozen=True)
class Fill:
    legs: tuple[Leg, ...]
    before: Portfolio
    after: Portfolio
    cost_xrp: Decimal


def costs_from_config(backtest: dict, route: str | None = None, multiplier: float = 1.0) -> dict[str, dict]:
    legs = backtest["execution"]["routes"][route or backtest["execution"]["route"]]
    scale = Decimal(str(multiplier)) / 10000
    return {
        name: {k.removesuffix("_bps"): Decimal(str(v)) * scale for k, v in leg.items()} for name, leg in legs.items()
    }


def filters_from_config(backtest: dict) -> dict[str, dict[str, Decimal]]:
    return {m: {k: Decimal(str(v)) for k, v in f.items()} for m, f in backtest["exchange_filters"].items()}


def make_leg(
    market: str, side: str, amount: Decimal, price: Decimal, cost: Mapping[str, Decimal], rule: Mapping | None
) -> Leg | None:
    """Sell `amount` of the base asset, or spend `amount` of the quote asset. None if too small."""
    base, quote = ASSETS[market]
    adverse = cost["half_spread"] + cost["slippage"]
    fill_price = price * (ONE - adverse if side == "SELL" else ONE + adverse)
    quantity = amount if side == "SELL" else amount / fill_price
    if rule is not None:
        quantity = (quantity / rule["quantity_step"]).to_integral_value(ROUND_DOWN) * rule["quantity_step"]
        if quantity < rule["min_quantity"] or quantity * fill_price < rule["min_notional"]:
            return None
    if quantity <= 0:
        return None
    received = quantity * fill_price if side == "SELL" else quantity
    return Leg(
        market, side, quantity, price, fill_price, received * cost["fee"], quote if side == "SELL" else base,
        quantity * price * cost["half_spread"], quantity * price * cost["slippage"],
    )  # fmt: skip


def settle(portfolio: Portfolio, leg: Leg) -> Portfolio:
    base, quote = ASSETS[leg.market]
    notional = leg.quantity * leg.fill_price
    if leg.side == "SELL":
        change = {base: -leg.quantity, quote: notional - leg.fee}
    else:
        # Dividing and multiplying back can exceed the balance in the last digit.
        change = {quote: -min(notional, getattr(portfolio, quote)), base: leg.quantity - leg.fee}
        if notional - getattr(portfolio, quote) > Decimal("1e-15") * max(ONE, notional):
            raise ArithmeticError("Order exceeds the balance")
    result = replace(portfolio, **{a: getattr(portfolio, a) + d for a, d in change.items()})
    if min(result.xrp, result.btc, result.usdt) < 0:
        raise ArithmeticError(f"Negative balance after {leg}")
    return result


def holding(portfolio: Portfolio, btc_price: Decimal, xrp_price: Decimal) -> str:
    return "BTC" if portfolio.btc * btc_price > portfolio.xrp * xrp_price else "XRP"


def exchange(
    portfolio: Portfolio,
    signal: str,
    amount: Decimal,
    btc_price: Decimal,
    xrp_price: Decimal,
    costs: Costs,
    filters: Filters | None = None,
    direct_price: Decimal | None = None,
) -> tuple[Portfolio, Fill | None]:
    """Move `amount` of XRP into BTC (BUY) or of BTC into XRP (SELL)."""

    def rule(market: str) -> Mapping | None:
        return None if filters is None else filters[market]

    if "XRPBTC" in costs:
        if direct_price is None:
            raise ValueError("The direct route needs the XRPBTC price")
        side = "SELL" if signal == "BUY" else "BUY"
        leg = make_leg("XRPBTC", side, amount, direct_price, costs["XRPBTC"], rule("XRPBTC"))
        if leg is None:
            return portfolio, None
        legs, after = (leg,), settle(portfolio, leg)
    else:
        prices = {"BTC": btc_price, "XRP": xrp_price}
        source, target = ("XRP", "BTC") if signal == "BUY" else ("BTC", "XRP")
        first = make_leg(f"{source}USDT", "SELL", amount, prices[source], costs[source], rule(f"{source}USDT"))
        if first is None:
            return portfolio, None
        middle = settle(portfolio, first)
        second = make_leg(f"{target}USDT", "BUY", middle.usdt, prices[target], costs[target], rule(f"{target}USDT"))
        if second is None:
            return portfolio, None
        legs, after = (first, second), settle(middle, second)
    fill = Fill(legs, portfolio, after, _cost_in_xrp(legs, btc_price, xrp_price))
    if "XRPBTC" not in costs and after.value_xrp(btc_price, xrp_price) > portfolio.value_xrp(btc_price, xrp_price) * (
        ONE + Decimal("1e-20")
    ):
        raise ArithmeticError("Trading created wealth")
    return after, fill


def rotate(
    portfolio: Portfolio,
    signal: str,
    btc_price: Decimal,
    xrp_price: Decimal,
    costs: Costs,
    filters: Filters | None = None,
    direct_price: Decimal | None = None,
) -> tuple[Portfolio, Fill | None]:
    """Move the whole balance into the favoured asset, unless it is already there."""
    favoured = {"BUY": "BTC", "SELL": "XRP"}.get(signal)
    if favoured is None or favoured == holding(portfolio, btc_price, xrp_price):
        return portfolio, None
    amount = portfolio.xrp if signal == "BUY" else portfolio.btc
    return exchange(portfolio, signal, amount, btc_price, xrp_price, costs, filters, direct_price)


def _cost_in_xrp(legs: tuple[Leg, ...], btc_price: Decimal, xrp_price: Decimal) -> Decimal:
    usdt_per = {"usdt": ONE, "btc": btc_price, "xrp": xrp_price}
    total = ZERO
    for leg in legs:
        quote = ASSETS[leg.market][1]
        total += leg.fee * usdt_per[leg.fee_asset] + (leg.spread_cost + leg.slippage_cost) * usdt_per[quote]
    return total / xrp_price
