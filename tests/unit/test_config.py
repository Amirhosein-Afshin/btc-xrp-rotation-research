import copy

import pytest

from src.utils.config import input_columns, label_span_bars, load_all, one_way_rotation_cost_bps, validate


@pytest.fixture
def cfg():
    return copy.deepcopy(load_all())


def test_shipped_configs_are_consistent(cfg):
    assert validate(cfg) == []


def test_feature_inventory(cfg):
    assert len(cfg["feature"]["features"]) == 54
    assert input_columns(cfg["feature"]) == 28


@pytest.mark.parametrize(
    ("path", "value", "expected"),
    [
        (("project", "splits", "test_fraction"), 0.3, "sum to 1"),
        (("project", "walk_forward", "embargo_bars"), 1, "embargo_bars"),
        (("project", "research", "base_timeframe"), "7m", "not acquired"),
        (("backtest", "trading_rule", "cost_multiple"), 0.5, "cost_multiple"),
        (("feature", "groups"), ["sentiment"], "group sentiment has no input"),
        (("backtest", "execution", "route"), "teleport", "route is not configured"),
        (("feature", "policy", "max_input_columns"), 27, "input columns"),
        (("data", "datasets", "onchain", "first_available"), "2020-01-01", "before the sample"),
        (("data", "availability", "onchain", "min_lag_hours"), 0, "publication lag"),
        (("evaluation", "gates", "G2", "criteria", "beats"), ["hold_xrp"], "both hold"),
        (("backtest", "execution", "signal_delay_bars"), 0, "signal_delay_bars"),
        (("optimization", "search", "allowed_partitions"), ["development", "test"], "test partition"),
        (("data", "sample", "end_utc"), "2017-01-01T00:00:00Z", "must precede"),
        (("data", "sample", "start_utc"), "2018-06-01T00:00:00", "must be UTC"),
    ],
)
def test_bad_settings_are_reported(cfg, path, value, expected):
    node = cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    if path[-1] == "start_utc":  # keep the two dates comparable
        node["end_utc"] = "2026-12-01T00:00:00"
    assert any(expected in e for e in validate(cfg))


def test_cost_and_label_span_arithmetic():
    leg = {"fee_bps": 10.0, "half_spread_bps": 1.0, "slippage_bps": 2.0}
    backtest = {
        "target": {"horizon_bars": 24},
        "execution": {
            "route": "via_usdt",
            "signal_delay_bars": 1,
            "routes": {"via_usdt": {"BTC": leg, "XRP": leg}, "direct": {"XRPBTC": leg}},
        },
    }
    assert one_way_rotation_cost_bps(backtest) == 26.0
    assert one_way_rotation_cost_bps(backtest, "direct") == 13.0
    assert label_span_bars(backtest) == 25
