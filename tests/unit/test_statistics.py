import numpy as np
import pytest

from src.evaluation import statistics as st
from src.evaluation.gates import evaluate_g2
from src.evaluation.stress import group_columns, moved
from src.utils.config import load_all

CFG = load_all()
SETTINGS = CFG["evaluation"]["bootstrap"]
CRITERIA = CFG["evaluation"]["gates"]["G2"]["criteria"]


def test_holm_by_hand():
    assert st.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_block_test_finds_an_effect_and_keeps_its_error_rate():
    rng = np.random.default_rng(0)
    assert st.block_test(rng.normal(0.2, 1, 2000), [2, 7, 21], SETTINGS, 1)["p"] < 0.01
    fast = SETTINGS | {"resamples": 300}
    hits = [st.block_test(rng.normal(size=600), [7], fast, i)["p"] < 0.05 for i in range(300)]
    assert np.mean(hits) < 0.10


def test_regime_difference():
    rng = np.random.default_rng(0)
    high = np.repeat(rng.random(100) > 0.5, 40)
    result = st.regime_difference(rng.normal(size=4000) + high, high, [48], SETTINGS, 1)
    assert result["estimate"] == pytest.approx(1, abs=0.1) and result["p"] < 0.01
    assert st.regime_difference(rng.normal(size=4000), high, [48], SETTINGS, 1)["p"] > 0.05


def test_newey_west_matches_the_plain_t_without_lags():
    x = np.random.default_rng(0).normal(0.1, 1, 500)
    assert st.robust_t(x, 0) == pytest.approx(x.mean() / (x.std() / np.sqrt(500)))


def test_overfitting_is_low_with_skill_and_about_half_without():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(1000, 40))
    skilled = noise.copy()
    skilled[:, 3] += 0.5
    assert st.overfitting_probability(skilled, 10) == 0
    luck = [st.overfitting_probability(rng.normal(size=(500, 40)), 6) for _ in range(60)]
    assert 0.35 < np.mean(luck) < 0.65


def test_reality_check_and_deflated_sharpe():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(800, 50))
    assert st.reality_check(noise, 7, 1000, 1) > 0.05
    skilled = noise.copy()
    skilled[:, 0] += 0.3
    assert st.reality_check(skilled, 7, 1000, 1) < 0.01
    variance = float(np.var(noise.mean(axis=0) / noise.std(axis=0)))
    assert st.deflated_sharpe(skilled[:, 0], variance, 50) > 0.95
    best = noise[:, np.argmax(noise.mean(axis=0))]
    assert st.deflated_sharpe(best, variance, 50) < 0.95


GOOD = {
    "growth": 1.0, "benchmarks": {"hold_xrp": 0.0, "hold_btc": -0.4, "fixed_50_50": 0.6}, "stressed": 0.5,
    "without_best": 0.1, "seeds": [1, 1, 1, 1, -1], "overfitting": 0.3, "trades": 30,
}  # fmt: skip


def test_gate_two_passes_only_if_every_criterion_is_met():
    assert evaluate_g2(**GOOD, criteria=CRITERIA)["passed"]
    for change in ({"growth": 0.6}, {"stressed": 0.0}, {"without_best": -0.1}, {"seeds": [1, 1, 1, -1, 0]},
                   {"overfitting": 0.31}, {"trades": 29}):  # fmt: skip
        decision = evaluate_g2(**GOOD | change, criteria=CRITERIA)
        assert not decision["passed"] and "not met" in decision["evidence"]


def test_groups_cover_every_column_once():
    groups = group_columns(CFG["feature"])
    onchain = groups.pop("onchain_columns")
    columns = [c for g in groups.values() for c in g]
    assert len(columns) == len(set(columns)) == 24 and len(onchain) == 3
    assert set(onchain) <= set(groups["market_regime"]) and len(groups["derivatives"]) == 3


def test_moved_settings_stay_valid():
    trial = {"parameters": {"n_estimators": 100, "subsample": 0.95}, "strategy": {"min_holding_bars": 0, "buy_margin_bps": 10.0}}
    up = moved(trial, 1.1)
    assert up["parameters"] == {"n_estimators": 110, "subsample": 1.0}
    assert up["strategy"] == {"min_holding_bars": 0, "buy_margin_bps": pytest.approx(11)}
