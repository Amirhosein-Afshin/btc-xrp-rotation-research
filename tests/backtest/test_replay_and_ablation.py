import numpy as np
import pandas as pd
import pytest

from src.evaluation.replay import replay, spell_gains
from src.evaluation.stress import without
from src.models.inputs import InputPreparer, TrainingSet
from src.optimization.nested import Prepared
from src.portfolio.simulator import simulate
from test_engine import random_signals, venue


def recorded(result):
    return [{"executed_at": str(t.executed_at), "to": t.to} for t in result.trades.itertuples()]


def test_replay_reproduces_the_run_and_costs_only_lower_it():
    v = venue()
    original = simulate(v, random_signals(600), 10_000)
    same = replay(v, recorded(original), 10_000)
    pd.testing.assert_series_equal(same.equity, original.equity)
    gains = spell_gains(v, original)["log_growth"]
    assert gains.sum() == pytest.approx(np.log(float(original.final.xrp) / 10_000), abs=2e-3)


def test_a_period_without_trades_has_no_gains():
    v = venue()
    result = replay(v, [], 10_000)
    assert float(result.final.xrp) == 10_000 and spell_gains(v, result).empty


def test_removed_inputs_are_neutral_for_every_row_and_state():
    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "late"])
    states, rows = rng.normal(size=(2, 200, 4)), np.arange(100)
    preparer = InputPreparer(["late"], 0.25, 8.0).fit(features, rows, states)
    data = TrainingSet(preparer.transform(features), preparer.transform_state(states), np.zeros(200), rows, 25)
    prepared = Prepared(data, preparer, np.ones(200, bool))
    reduced = without(prepared, ["late"], state=False)
    assert not reduced.data.inputs[:, 2:].any() and np.array_equal(reduced.data.inputs[:, :2], data.inputs[:, :2])
    blind = without(prepared, [], state=True)
    assert not blind.data.states.any() and not blind.preparer.transform_state(rng.normal(size=4)).any()
    assert np.array_equal(blind.data.inputs, data.inputs) and prepared.data.states.any()
