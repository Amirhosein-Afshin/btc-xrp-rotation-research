import copy

import pandas as pd
import pytest

from src.data.load import load_partition
from src.preprocessing import clean
from src.preprocessing.availability import asof_join, onchain_available_at
from src.utils.config import load_all
from src.validation.boundary import BoundaryConflict, fix_boundary
from src.validation.partitions import PartitionNotAllowed


def ts(text):
    return pd.Timestamp(text, tz="UTC")


class Recorder(dict):
    def __call__(self, rule, series, times, action, reason):
        self[rule] = self.get(rule, 0) + len(times)


def bars(hours, volume=1.0):
    times = pd.to_datetime([f"2024-01-01 {h:02d}:00" for h in hours], utc=True)
    frame = pd.DataFrame({field: 1.0 for field in clean.BAR_FIELDS}, index=range(len(hours)))
    frame["volume"] = volume
    frame["open_time"], frame["close_time"] = times, times + pd.Timedelta("59min59.999s")
    return frame


def test_gaps_stay_empty_and_are_not_tradable():
    log = Recorder()
    second = bars([0, 1, 3])
    second.loc[2, "volume"] = 0.0
    panel = clean.market_panel({"A": bars([0, 1, 3]), "B": second}, ts("2024-01-01"), ts("2024-01-01 04:00"), log)
    assert len(panel) == 4
    assert pd.isna(panel["A_close"][2])
    assert panel["tradable"].tolist() == [True, True, False, False]
    assert (panel["available_at"] - panel["open_time"] == pd.Timedelta("1h")).all()
    assert log == {"missing bar": 2, "zero volume": 1, "short bar": 0}


def test_duplicate_bars_are_refused():
    with pytest.raises(ValueError, match="duplicated"):
        clean.market_panel({"A": bars([0, 0])}, ts("2024-01-01"), ts("2024-01-01 02:00"), Recorder())


def test_open_interest_cleaning():
    times = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:00", "2024-01-01 00:05"], utc=True)
    raw = pd.DataFrame({"create_time": times, "sum_open_interest": [5.0, 5.0, 0.0]})
    log = Recorder()
    result = clean.open_interest(raw, "X", 10, 0.2, log)
    assert result["open_interest"].tolist() == [5.0]
    assert result["available_at"][0] == ts("2024-01-01 00:10")
    assert log["exact duplicate row"] == 1 and log["zero open interest"] == 1
    raw["sum_open_interest"] = [5.0, 6.0, 7.0]
    with pytest.raises(ValueError, match="conflicting"):
        clean.open_interest(raw, "X", 10, 0.2, Recorder())


def test_asof_join_uses_only_published_values():
    events = pd.DataFrame(
        {
            "time": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"], utc=True),
            # The value for 2 January arrives after the one for 3 January.
            "available_at": pd.to_datetime(["2024-01-03", "2024-01-06", "2024-01-05"], utc=True),
            "v": [1.0, 2.0, 3.0],
        }
    )
    moments = pd.to_datetime(
        ["2024-01-02 23:00", "2024-01-03 00:00", "2024-01-04 23:00", "2024-01-05 00:00", "2024-01-07 00:00", "2024-01-20 00:00"], utc=True
    )
    joined = asof_join(pd.DatetimeIndex(moments), events, max_age_hours=168)
    assert joined["v"].fillna(-1).tolist() == [-1, 1, 1, 3, 3, -1]


def test_vectorized_availability_matches_single_values():
    days = pd.Series(pd.to_datetime(["2024-03-01"] * 3, utc=True))
    completed = days + pd.Timedelta(days=1) + pd.to_timedelta([3, 118, 58000], unit="h")
    result = onchain_available_at(days, completed, 24, 720)
    expected = [onchain_available_at(d, c, 24, 720) for d, c in zip(days, completed)]
    assert result.tolist() == expected


def test_outlier_score_ignores_the_future():
    price = pd.Series([100.0, 101.0] * 100)
    open_, close = price, price.shift(-1, fill_value=100.0)
    close.iloc[150] = 200.0
    found = clean.robust_outliers(open_, close, 50, 12)
    assert found.index.tolist() == [150]
    assert clean.robust_outliers(open_[:151], close[:151], 50, 12).equals(found)


def test_boundary_cannot_move(tmp_path):
    cfg = copy.deepcopy(load_all())
    assert fix_boundary(tmp_path, cfg) == ts("2025-03-20")
    assert fix_boundary(tmp_path, cfg) == ts("2025-03-20")
    cfg["project"]["splits"]["development_fraction"] = 0.7
    with pytest.raises(BoundaryConflict):
        fix_boundary(tmp_path, cfg)


def test_loader_refuses_the_test_partition(tmp_path):
    with pytest.raises(PartitionNotAllowed):
        load_partition("market_1h", "test", 6, tmp_path)


def test_batch_computed_history_gets_the_minimum_lag():
    days = pd.to_datetime(["2021-02-10", "2021-02-26", "2021-03-10"], utc=True)
    completed = pd.to_datetime(["2021-02-28 20:00", "2021-02-28 20:00", "2021-03-14 00:00"], utc=True)
    raw = pd.DataFrame({"time": days, "AssetEODCompletionTime": [int(c.timestamp()) for c in completed], "v": 1.0})
    result = clean.onchain(raw, "x", 24, 720, ts("2021-03-01"), Recorder())
    assert result["publication_time_known"].tolist() == [False, False, True]
    assert result["available_at"].tolist() == [ts("2021-02-12"), ts("2021-02-28"), ts("2021-03-14")]
