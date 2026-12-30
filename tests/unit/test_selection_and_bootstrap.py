import numpy as np
import pytest

from src.evaluation.bootstrap import block_interval
from src.optimization.selection import choose, score
from src.utils.config import load_all

SELECTION = load_all()["evaluation"]["selection"]


def fold(growth, drawdown=0.2, trades=10):
    return {"log_growth": growth, "max_drawdown_xrp": drawdown, "rebalances": trades}


def test_score_by_hand():
    result = score([fold(0.1), fold(0.3, 0.4), fold(0.2)], SELECTION)
    assert result["score"] == pytest.approx(0.2 - 0.5 * 0.4 - 0.5 * np.std([0.1, 0.3, 0.2]))
    assert result["feasible"]


def test_constraints_come_before_the_score():
    wild = score([fold(5, drawdown=0.6)] * 3, SELECTION) | {"name": "wild"}
    idle = score([fold(0, 0, trades=0)] * 3, SELECTION) | {"name": "idle"}
    weak = score([fold(-0.1)] * 3, SELECTION) | {"name": "weak"}
    assert choose([wild, idle, weak])["name"] == "weak"
    assert choose([idle, score([fold(-0.4, trades=1)] * 3, SELECTION) | {"name": "bad"}])["name"] == "idle"


def test_block_interval_covers_and_widens_with_dependence():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=20_000)
    low, high = block_interval(noise, 24, 2000, 0.95, rng)
    assert low < noise.mean() < high
    assert high - low == pytest.approx(2 * 1.96 / np.sqrt(20_000), rel=0.15)
    smooth = np.convolve(noise, np.ones(24), "same")
    low, high = block_interval(smooth, 168, 2000, 0.95, rng)
    assert high - low > 3 * 2 * 1.96 * smooth.std() / np.sqrt(20_000)
