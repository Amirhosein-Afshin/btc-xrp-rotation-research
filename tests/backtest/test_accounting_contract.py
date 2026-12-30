"""Phase 05 contract for the portfolio engine.

rotate(portfolio, signal, btc_price, xrp_price, costs) -> (portfolio, fill | None)
Portfolio(xrp, btc); costs maps BTC/XRP to fee, half_spread and slippage as fractions.
Quantity rounding is tested separately once exchange filters are known.
"""

from decimal import Decimal as D

import pytest

pytestmark = pytest.mark.phase(5)

FREE = {a: {"fee": D(0), "half_spread": D(0), "slippage": D(0)} for a in ("BTC", "XRP")}
PAID = {
    "BTC": {"fee": D("0.001"), "half_spread": D("0.0001"), "slippage": D("0.0002")},
    "XRP": {"fee": D("0.001"), "half_spread": D("0.0002"), "slippage": D("0.0002")},
}


def start():
    from src.portfolio.engine import Portfolio

    return Portfolio(xrp=D(10000), btc=D(0))


def test_costless_round_trip_is_exact():
    from src.portfolio.engine import rotate

    p, _ = rotate(start(), "BUY", D(100000), D(2), FREE)
    assert (p.xrp, p.btc) == (D(0), D("0.2"))
    p, _ = rotate(p, "SELL", D(100000), D(2), FREE)
    assert (p.xrp, p.btc) == (D(10000), D(0))


def test_each_cost_is_charged_exactly_once_per_leg():
    from src.portfolio.engine import rotate

    p, _ = rotate(start(), "BUY", D(100000), D(2), PAID)
    usdt = D(10000) * D(2) * (1 - D("0.0004")) * (1 - D("0.001"))
    expected = usdt * (1 - D("0.001")) / (D(100000) * (1 + D("0.0003")))
    assert float(p.btc) == pytest.approx(float(expected), rel=1e-12)


@pytest.mark.parametrize("signal", ["SELL", "NEUTRAL"])
def test_no_trade_when_position_already_matches(signal):
    from src.portfolio.engine import rotate

    before = start()
    after, fill = rotate(before, signal, D(100000), D(2), PAID)
    assert after == before and fill is None
