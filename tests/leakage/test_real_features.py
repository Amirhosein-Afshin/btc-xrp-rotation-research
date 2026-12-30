"""On the real development data: nothing published after a moment may affect features up to it."""

import pandas as pd
import pytest

from src.data.load import load_partition
from src.features.engine import EVENT_TABLES, bars_from_market, column_specs, compute_features
from src.utils.config import ROOT, load_all

pytestmark = pytest.mark.phase(4)


@pytest.fixture(scope="module")
def tables():
    return {name: load_partition(name, "development", 4, ROOT) for name in ["market_1h", *EVENT_TABLES]}


@pytest.fixture(scope="module")
def saved():
    return load_partition("features", "development", 4, ROOT).set_index("open_time")


# Quiet periods, the delayed on-chain publication of July 2022, an outage, and the 2023 rally.
@pytest.mark.parametrize("moment", ["2019-05-15 15:00", "2021-07-26 05:00", "2022-07-07 12:00", "2023-07-13 18:00"])
def test_removing_the_future_changes_nothing(tables, saved, moment):
    cut = pd.Timestamp(moment, tz="UTC")
    past = {name: table[table["available_at"] <= cut].reset_index(drop=True) for name, table in tables.items()}
    recomputed = compute_features(bars_from_market(past.pop("market_1h")), past)
    expected = saved.loc[: recomputed.index[-1], recomputed.columns]
    assert recomputed.index[-1] == cut - pd.Timedelta("1h")
    recomputed = recomputed.loc[expected.index]
    pd.testing.assert_frame_equal(recomputed, expected, check_freq=False, rtol=1e-12, atol=1e-12)


def test_saved_table_matches_the_configuration(saved):
    cfg = load_all()
    columns = [c for c in saved if c != "available_at"]
    assert columns == list(column_specs(cfg["feature"]))
    assert len(columns) == 24
    assert saved.index.min() == pd.Timestamp(cfg["data"]["sample"]["start_utc"])
    assert (saved["available_at"] - saved.index == pd.Timedelta("1h")).all()
