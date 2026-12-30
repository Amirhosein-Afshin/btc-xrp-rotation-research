"""The only way later phases read processed data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.validation.partitions import assert_partition_allowed

PROCESSED = Path("data/processed")


def load_partition(name: str, partition: str, phase: int, root: Path) -> pd.DataFrame:
    """Load one table, such as "market_1h", after checking that this phase may read it."""
    assert_partition_allowed(partition, phase, root)
    return pd.read_parquet(root / PROCESSED / partition / f"{name}.parquet")
