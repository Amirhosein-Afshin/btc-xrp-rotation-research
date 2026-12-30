import json

import numpy as np
import pandas as pd
import pytest

from src.data.load import load_partition
from src.targets.labels import relative_forward_return
from src.utils.config import ROOT, load_all
from src.validation.partitions import PartitionNotAllowed

pytestmark = pytest.mark.phase(5)


def load(name):
    return load_partition(name, "development", 5, ROOT).set_index("open_time")


def test_no_label_needs_a_price_from_the_test_period():
    labels, boundary = load("labels"), json.loads((ROOT / "data/metadata/partitions.json").read_text())["test_start"]
    for horizon in load_all()["backtest"]["target"]["candidate_horizons"]:
        last = labels[f"target_{horizon}h"].last_valid_index()
        assert last + pd.Timedelta(hours=1 + horizon) < pd.Timestamp(boundary)


def test_labels_use_only_prices_after_the_decision():
    market, labels = load("market_1h"), load("labels")
    decision = pd.Timestamp("2023-07-13 12:00", tz="UTC")
    changed = market.copy()
    changed.loc[:decision, ["BTCUSDT_open", "XRPUSDT_open"]] *= 7
    again = relative_forward_return(changed["BTCUSDT_open"], changed["XRPUSDT_open"], 24, 1)
    assert again[decision] == labels["target_24h"][decision]
    assert not np.isnan(again[decision])


def test_labels_in_the_test_partition_cannot_be_loaded():
    with pytest.raises(PartitionNotAllowed):
        load_partition("market_1h", "test", 5, ROOT)
