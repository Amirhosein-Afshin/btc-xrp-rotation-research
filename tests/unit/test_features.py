import numpy as np
import pandas as pd
import pytest

from src.features import relative as rel
from src.features.diagnostics import effective_dimensions, redundant_pairs
from src.features.engine import column_specs, compute_features, daily_features
from src.utils.config import load_all

W = rel.Windows(1.0)


def hourly(n):
    return pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")


def random_prices(n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=hourly(n))


def test_every_configured_column_is_implemented_and_named():
    cfg = load_all()["feature"]
    core = column_specs(cfg)
    assert len(core) == 24
    assert {s["group"] for s in core.values()} == set(cfg["groups"]) - {"portfolio_state"}
    assert {"relative_momentum_24h", "relative_momentum_168h", "btc_mvrv_zscore_365d"} <= set(core)


def test_drawdown_by_hand():
    b, x = pd.Series([1.0, 2.0, 1.0]), pd.Series([1.0, 1.0, 1.0])
    assert rel.relative_drawdown(b, x, 3, W).iloc[-1] == pytest.approx(-np.log(2))


def test_beta_and_residual_of_an_exact_relationship():
    b = random_prices(60)
    x = b**2  # log returns are exactly twice those of BTC
    assert rel.rolling_beta(b, x, 20, W).dropna().to_numpy() == pytest.approx(2.0)
    residual = rel.log_change(x, 1) - rel.rolling_beta(b, x, 20, W).shift(1) * rel.log_change(b, 1)
    assert residual.dropna().abs().max() < 1e-9


def test_beta_matches_a_regression():
    b, x = random_prices(50, 1), random_prices(50, 2)
    rb, rx = rel.log_change(b, 1).iloc[-20:], rel.log_change(x, 1).iloc[-20:]
    assert rel.rolling_beta(b, x, 20, W).iloc[-1] == pytest.approx(np.polyfit(rb, rx, 1)[0])


def test_order_flow_and_volume_by_hand():
    volume, taker = pd.Series([10.0, 30.0]), pd.Series([10.0, 0.0])
    assert rel.taker_imbalance(volume, taker, 2, W).iloc[-1] == pytest.approx(2 * 10 / 40 - 1)
    flat, surge = pd.Series([1.0] * 4), pd.Series([1.0, 1.0, 1.0, 5.0])
    # XRP: last hour 5 against an average of 2.
    assert rel.relative_volume(flat, surge, 1, 4, W).iloc[-1] == pytest.approx(-np.log(2.5))


def test_window_coverage_rule():
    values = pd.Series([1.0] * 9 + [np.nan])
    assert rel.Windows(0.9).over(values, 10).mean().iloc[-1] == 1.0
    values.iloc[0] = np.nan
    assert np.isnan(rel.Windows(0.9).over(values, 10).mean().iloc[-1])


def daily_table(n, mvrv, addresses=1000.0):
    days = pd.date_range("2020-01-01", periods=n, freq="1D", tz="UTC")
    return pd.DataFrame(
        {"time": days, "CapMVRVCur": mvrv, "AdrActCnt": addresses, "PriceUSD": mvrv, "available_at": days + pd.Timedelta("48h")}
    )


def test_onchain_feature_waits_for_every_value_it_uses():
    n = 40
    rng = np.random.default_rng(0)
    btc, xrp = daily_table(n, rng.uniform(1, 2, n)), daily_table(n, rng.uniform(1, 2, n))
    late = pd.Timestamp("2020-03-01", tz="UTC")
    xrp.loc[20, "available_at"] = late
    parameters = {"min_window_coverage": 0.9, "address_smoothing_days": 7}
    table = daily_features(btc, xrp, {"m": ("relative_mvrv_zscore", 10)}, parameters)
    assert table["available_at"].iloc[19] == btc["available_at"].iloc[19]
    assert (table["available_at"].iloc[20:] >= late).all()


def test_zero_addresses_do_not_create_infinite_values():
    btc = daily_table(60, 1.0)
    btc.loc[30, "AdrActCnt"] = 0
    parameters = {"min_window_coverage": 0.8, "address_smoothing_days": 7}
    wanted = {"a": ("relative_active_address_growth", 5)}
    assert not np.isinf(daily_features(btc, daily_table(60, 1.0), wanted, parameters)["a"]).any()


def test_incomplete_grid_is_refused():
    bars = pd.DataFrame({"btc_close": 1.0, "xrp_close": 1.0}, index=hourly(5).delete(2))
    with pytest.raises(ValueError, match="hourly grid"):
        compute_features(bars)


def test_diagnostics_on_known_cases():
    same = pd.DataFrame(np.ones((3, 3)), index=list("abc"), columns=list("abc"))
    assert effective_dimensions(same) == pytest.approx(1)
    independent = pd.DataFrame(np.eye(3), index=list("abc"), columns=list("abc"))
    assert effective_dimensions(independent) == pytest.approx(3)
    assert len(redundant_pairs(same, 0.95)) == 3 and redundant_pairs(independent, 0.5).empty


def test_correlation_and_trend_efficiency_of_known_series():
    b = random_prices(60)
    assert rel.rolling_correlation(b, b**2, 20, W).dropna().to_numpy() == pytest.approx(1.0)
    assert rel.rolling_correlation(b, 1 / b, 20, W).dropna().to_numpy() == pytest.approx(-1.0)
    flat = pd.Series(1.0, index=b.index)
    straight = pd.Series(np.exp(np.arange(60) * 0.01), index=b.index)
    zigzag = pd.Series(np.exp(np.arange(60) % 2 * 0.01), index=b.index)
    assert rel.trend_efficiency(straight, flat, 20, W).iloc[-1] == pytest.approx(1)
    assert rel.trend_efficiency(zigzag, flat, 20, W).iloc[-1] == pytest.approx(0, abs=1e-9)


def test_downside_volatility_ignores_gains():
    price = pd.Series(np.exp(np.cumsum([0, 0.02, -0.01, 0.03, -0.01])))
    assert rel.downside_vol(price, 4, W).iloc[-1] == pytest.approx(np.sqrt(2 * 0.01**2 / 4))


def test_btc_trend_and_volatility_rank():
    n = 80
    rng = np.random.default_rng(1)
    calm_then_wild = np.exp(np.cumsum(rng.normal(0, np.r_[np.full(70, 0.001), np.full(10, 0.1)])))
    table = daily_table(n, calm_then_wild)
    parameters = {"min_window_coverage": 1.0, "address_smoothing_days": 7, "regime_vol_days": 5}
    wanted = {"trend": ("btc_trend", 20), "rank": ("btc_vol_percentile", 40)}
    result = daily_features(table, table, wanted, parameters)
    assert result["trend"].iloc[-1] == pytest.approx(np.log(calm_then_wild[-1] / calm_then_wild[-20:].mean()))
    assert result["rank"].iloc[72] == 1.0
