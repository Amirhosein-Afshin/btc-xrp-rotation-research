import numpy as np
import pytest

from src.portfolio.simulator import simulate
from src.portfolio.state import STATE_COLUMNS, random_positions, state_path
from src.utils.config import load_all
from test_engine import random_signals, venue

FEATURES = load_all()["feature"]
SETTINGS = FEATURES["portfolio_state"]


def held(result):
    return (result.in_btc > 0.5).to_numpy()


def test_columns_match_the_configuration():
    assert STATE_COLUMNS == [f["name"] for f in FEATURES["features"] if f["role"] == "state"]


def test_wealth_agrees_with_the_portfolio_engine():
    v = venue(filters=False, halted=[50, 51, 300])
    result = simulate(v, random_signals(600), 10000)
    state = state_path(v, held(result), SETTINGS | {"drawdown_window_bars": 100})
    wealth = np.log(result.equity.iloc[:-1])
    expected = wealth - wealth.rolling(100, min_periods=1).max()
    # The engine starts at 10,000 XRP before the first bar; so does the state.
    assert state["wealth_drawdown"].iloc[:-1].to_numpy() == pytest.approx(expected.to_numpy(), abs=1e-9)


def test_values_by_hand():
    v = venue(10)
    positions = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    state = state_path(v, positions, SETTINGS)
    ratio = lambda b, x: np.log(b / x)  # noqa: E731
    entry = ratio(v.btc_open[3], v.xrp_open[3])
    assert state["holding_btc"].tolist() == positions.astype(float).tolist()
    assert state["time_since_trade"].iloc[5] == pytest.approx(np.log(3))
    assert state["gain_since_entry"].iloc[5] == pytest.approx(ratio(v.btc_close[5], v.xrp_close[5]) - entry)
    exit_ratio = ratio(v.btc_open[6], v.xrp_open[6])
    assert state["gain_since_entry"].iloc[8] == pytest.approx(exit_ratio - ratio(v.btc_close[8], v.xrp_close[8]))


def test_state_does_not_depend_on_the_future():
    v = venue(400)
    positions = random_positions(v, SETTINGS, np.random.default_rng(0))
    full = state_path(v, positions, SETTINGS).iloc[:250]
    short = state_path(v.between(0, 250), positions[:250], SETTINGS)
    assert np.array_equal(full.to_numpy(), short.to_numpy())


def test_random_positions_cover_both_assets_and_never_trade_in_a_halt():
    v = venue(5000, halted=range(1000, 1100))
    paths = [random_positions(v, SETTINGS, np.random.default_rng(s)) for s in range(20)]
    assert 0.3 < np.mean(paths) < 0.7
    for path in paths:
        switched = np.flatnonzero(np.diff(path.astype(int), prepend=0))
        assert v.tradable[switched].all()
