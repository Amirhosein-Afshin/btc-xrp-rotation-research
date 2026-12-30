"""Phase 03 contract: src.preprocessing.availability.onchain_available_at.

day is the UTC date the metric describes; completed_at is the provider's completion time.
"""

import pandas as pd
import pytest

pytestmark = pytest.mark.phase(3)

DAY = pd.Timestamp("2024-03-01", tz="UTC")
DAY_END = pd.Timestamp("2024-03-02", tz="UTC")


@pytest.mark.parametrize(
    ("delay_hours", "expected_lag_hours"),
    [(3, 24), (118, 118), (58000, 24)],  # usual, late, back-computed years afterwards
)
def test_onchain_value_waits_for_publication(delay_hours, expected_lag_hours):
    from src.preprocessing.availability import onchain_available_at

    completed = DAY_END + pd.Timedelta(hours=delay_hours)
    result = onchain_available_at(DAY, completed, min_lag_hours=24, backfill_limit_hours=720)
    assert result == DAY_END + pd.Timedelta(hours=expected_lag_hours)
