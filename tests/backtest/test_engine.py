from decimal import Decimal as D

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import performance
from src.portfolio import benchmarks, engine
from src.portfolio.decision import decide, signals_from_forecast
from src.portfolio.engine import Portfolio, rotate
from src.portfolio.ledger import replay
from src.portfolio.simulator import Venue, simulate, simulate_balanced
from src.utils.config import load_all

BACKTEST = load_all()["backtest"]
FREE = {a: {"fee": D(0), "half_spread": D(0), "slippage": D(0)} for a in ("BTC", "XRP")}


def venue(n=600, seed=0, route="via_usdt", costs=None, filters=True, halted=()):
    rng = np.random.default_rng(seed)
    btc = 30000 * np.exp(np.cumsum(rng.normal(0, 0.006, n + 1)))
    xrp = 0.5 * np.exp(np.cumsum(rng.normal(0, 0.009, n + 1)))
    tradable = np.ones(n, dtype=bool)
    tradable[list(halted)] = False
    return Venue(
        index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"),
        btc_open=btc[:-1], xrp_open=xrp[:-1], direct_open=xrp[:-1] / btc[:-1], btc_close=btc[1:], xrp_close=xrp[1:],
        tradable=tradable, costs=costs or engine.costs_from_config(BACKTEST, route),
        filters=engine.filters_from_config(BACKTEST) if filters else None, delay=1,
    )  # fmt: skip


def random_signals(n, seed=1):
    return np.random.default_rng(seed).choice(["BUY", "SELL", "NEUTRAL"], n, p=[0.02, 0.02, 0.96])


def test_rounding_keeps_the_remainder():
    filters = engine.filters_from_config(BACKTEST)
    p, fill = rotate(Portfolio(D("10000.07"), D(0)), "BUY", D(100000), D(2), FREE, filters)
    assert p.xrp == D("0.07") and p.btc == D("0.2") and p.usdt == 0
    p, _ = rotate(Portfolio(D("10000"), D(0)), "BUY", D(99999), D(2), FREE, filters)
    assert p.btc == D("0.20000") and p.usdt == D(20000) - D("0.2") * D(99999)


def test_orders_below_the_minimum_are_not_placed():
    filters = engine.filters_from_config(BACKTEST)
    small = Portfolio(D("2"), D(0))
    assert rotate(small, "BUY", D(100000), D(2), FREE, filters) == (small, None)


def test_direct_route_by_hand():
    costs = {"XRPBTC": {"fee": D("0.001"), "half_spread": D("0.0004"), "slippage": D("0.0001")}}
    p, _ = rotate(Portfolio(D(10000), D(0)), "BUY", D(100000), D(2), costs, direct_price=D("0.00002"))
    assert p.btc == D(10000) * D("0.00002") * D("0.9995") * D("0.999")
    back, _ = rotate(p, "SELL", D(100000), D(2), costs, direct_price=D("0.00002"))
    assert float(back.xrp) == pytest.approx(float(p.btc * D("0.999") / (D("0.00002") * D("1.0005"))))


def test_cost_breakdown_explains_the_whole_loss():
    costs = engine.costs_from_config(BACKTEST)
    before = Portfolio(D(10000), D(0))
    after, fill = rotate(before, "BUY", D(100000), D(2), costs)
    lost = before.value_xrp(D(100000), D(2)) - after.value_xrp(D(100000), D(2))
    assert float(fill.cost_xrp) == pytest.approx(float(lost), rel=1e-12)
    assert float(lost) == pytest.approx(27, rel=0.005)  # 27 bps of 10,000


@pytest.mark.parametrize("route", ["via_usdt", "direct"])
def test_ledger_replay_reproduces_the_final_balances(route):
    result = simulate(venue(route=route), random_signals(600), 10000)
    assert len(result.trades) > 5
    rebuilt = replay(result.ledger, {"xrp": D(10000)})
    for asset, amount in rebuilt.items():
        assert float(amount) == pytest.approx(float(getattr(result.final, asset)), abs=1e-12)


def test_execution_happens_one_bar_after_the_decision():
    signals = np.full(50, "NEUTRAL", dtype=object)
    signals[10] = "BUY"
    v = venue(50)
    result = simulate(v, signals, 10000)
    first = result.ledger.iloc[0]
    assert (first["decided_at"], first["executed_at"]) == (v.index[10], v.index[11])
    assert float(first["reference_price"]) == v.xrp_open[11]


def test_later_prices_never_change_earlier_equity():
    v, signals = venue(300), random_signals(300)
    full = simulate(v, signals, 10000)
    short = simulate(v.between(0, 200), signals[:200], 10000)
    pd.testing.assert_series_equal(full.equity.iloc[:199], short.equity.iloc[:199])


def test_nothing_trades_during_a_halt():
    signals = np.full(50, "NEUTRAL", dtype=object)
    signals[10] = "BUY"
    assert len(simulate(venue(50, halted=[11]), signals, 10000).ledger) == 0
    signals[12] = "BUY"
    result = simulate(venue(50, halted=[11]), signals, 10000)
    assert result.trades["bar"].iloc[0] == 13


def test_minimum_holding_period():
    signals = np.array(["BUY", "SELL"] * 25)
    result = simulate(venue(50), signals, 10000, min_holding_bars=12)
    assert result.trades["bar"].iloc[:-1].diff().dropna().min() >= 12


def test_hold_xrp_is_exactly_flat_and_hold_btc_matches_hand_calculation():
    v = venue(100, filters=False, costs=FREE)
    assert (simulate(v, benchmarks.hold_xrp_signals(100), 10000).equity == 10000).all()
    final = simulate(v, benchmarks.hold_btc_signals(100), 10000).final.xrp
    expected = 10000 * (v.btc_open[99] / v.btc_open[1]) / (v.xrp_open[99] / v.xrp_open[1])
    assert float(final) == pytest.approx(expected)


def test_balanced_portfolio_starts_half_in_btc_and_rebalances_monthly():
    result = simulate_balanced(venue(24 * 70), 10000)
    assert result.in_btc.iloc[1] == pytest.approx(0.5, abs=0.02)
    assert list(result.trades["executed_at"].dt.month) == [1, 2, 3, 3]
    assert float(result.final.btc) * 60000 < 10
    assert float(replay(result.ledger, {"xrp": D(10000)})["xrp"]) == pytest.approx(float(result.final.xrp))


def test_fast_growth_formula_agrees_with_the_ledger():
    v = venue(filters=False)
    result = simulate(v, random_signals(600), 10000)
    entries, exits = benchmarks.btc_spells(result)
    growth = np.log(float(result.final.xrp) / 10000)
    assert benchmarks.spell_growth(v, entries, exits) == pytest.approx(growth, abs=1e-12)


def test_random_timing_keeps_trades_and_time_and_has_no_skill():
    v = venue(4000, costs=FREE)
    entries, exits = np.array([100, 900, 2000]), np.array([400, 1000, 2600])
    growth = benchmarks.random_timing(v, entries, exits, 4000, np.random.default_rng(0))
    assert growth.std() > 0
    # Averaged over all starting points, only the drift of the ratio over 1000 of 4000 bars remains.
    drift = np.log(v.btc_open / v.xrp_open)
    assert growth.mean() == pytest.approx((drift[-1] - drift[0]) * 1000 / 4000, abs=0.15)


def test_vectorized_rule_agrees_with_the_scalar_rule():
    forecasts = np.array([-60.0, -47.0, 0.0, 37.0, 38.0, np.nan])
    signals = signals_from_forecast(forecasts, 37, 47)
    for held, own in (("XRP", "SELL"), ("BTC", "BUY")):
        expected = [decide(held, f, 37, 47) for f in forecasts]
        assert ["NEUTRAL" if s == own else s for s in signals] == expected


def test_metrics_by_hand():
    v = venue(48, filters=False, costs=FREE)
    flat = performance(simulate(v, benchmarks.hold_xrp_signals(48), 10000), 2.0)
    assert flat["log_growth"] == flat["max_drawdown_xrp"] == flat["sharpe_xrp"] == 0 and flat["usd_value"] == 20000
    held = performance(simulate(v, benchmarks.hold_btc_signals(48), 10000), 2.0)
    assert held["turnover"] == pytest.approx(2) and held["rebalances"] == 2
    assert held["time_in_btc"] == pytest.approx(47 / 48)
