import numpy as np
import pytest

from src.evaluation.gates import evaluate_g1
from src.portfolio.follow import backtest, signals_from_forecaster
from src.portfolio.simulator import simulate
from src.portfolio.state import state_path
from src.utils.config import load_all
from test_engine import venue

SETTINGS = load_all()["feature"]["portfolio_state"]


def test_forecaster_receives_the_state_its_own_trades_produced():
    v = venue(600, halted=[100, 101, 102, 350], filters=False)
    noise = np.random.default_rng(3).normal(0, 0.006, 600)
    seen = {}

    def forecast(t, state):
        seen[t] = state
        return noise[t] - 0.05 * state[2]

    result = backtest(v, forecast, SETTINGS, 37, 37, 10000, min_holding_bars=6)
    assert len(result.trades) > 10
    actual = state_path(v, (result.in_btc > 0.5).to_numpy(), SETTINGS)
    for t, state in seen.items():
        assert state == pytest.approx(tuple(actual.iloc[t]), abs=1e-12)


def test_state_independent_forecasts_match_the_plain_simulator():
    v = venue(600, halted=[200, 201])
    values = np.random.default_rng(4).normal(0, 0.004, 600)
    values[50:60] = np.nan
    result = backtest(v, lambda t, s: values[t], SETTINGS, 37, 47, 10000)
    plain = np.select([values * 1e4 > 37, values * 1e4 < -47], ["BUY", "SELL"], "NEUTRAL")
    assert result.final == simulate(v, plain, 10000).final
    assert (signals_from_forecaster(v, lambda t, s: np.nan, SETTINGS, 1, 1) == "NEUTRAL").all()


CRITERIA = {"median_fold_log_growth_above": 0.0, "min_positive_folds": 4, "min_random_timing_percentile": 90}


@pytest.mark.parametrize(
    ("folds", "percentile", "passes"),
    [
        ([0.1, 0.1, 0.1, 0.1, -1, -1], 90, True),
        ([0.1, 0.1, 0.1, 0.1, -1, -1], 89, False),
        ([0.5, 0.5, 0.5, -0.1, -0.1, -0.1], 99, False),
    ],
)
def test_gate_one_needs_every_criterion(folds, percentile, passes):
    weak = {"other": [-1.0] * 6}
    decision = evaluate_g1({"rule": folds} | weak, {"rule": percentile, "other": 99}, CRITERIA)
    assert decision["passed"] is passes
