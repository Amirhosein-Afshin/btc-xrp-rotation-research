"""Quality checks on the real cleaned data. Only the development partition is opened."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data.load import load_partition
from src.utils.config import ROOT, load_all

pytestmark = pytest.mark.phase(3)

TABLES = [
    "market_1h", "onchain_btc", "onchain_xrp",
    *(f"{kind}_{s}" for kind in ("funding", "premium", "open_interest") for s in ("BTCUSDT", "XRPUSDT")),
]  # fmt: skip


def load(name):
    return load_partition(name, "development", 3, ROOT)


@pytest.fixture(scope="module")
def boundary():
    return pd.Timestamp(json.loads((ROOT / "data/metadata/partitions.json").read_text())["test_start"])


@pytest.fixture(scope="module")
def market():
    return load("market_1h")


@pytest.mark.parametrize("name", TABLES)
def test_nothing_in_development_was_published_after_the_boundary(name, boundary):
    table = load(name)
    assert table["available_at"].notna().all()
    assert table["available_at"].max() <= boundary


def test_hours_are_complete_and_ordered(market):
    assert (market["open_time"].diff().dropna() == pd.Timedelta("1h")).all()


@pytest.mark.parametrize("symbol", ["BTCUSDT", "XRPUSDT", "XRPBTC"])
def test_bars_are_internally_consistent(market, symbol):
    bar = market[[f"{symbol}_{f}" for f in ("open", "high", "low", "close", "volume", "taker_buy_volume")]].dropna()
    bar.columns = ["open", "high", "low", "close", "volume", "taker"]
    assert (bar["low"] > 0).all()
    assert (bar["high"] >= bar[["open", "close"]].max(axis=1)).all()
    assert (bar["low"] <= bar[["open", "close"]].min(axis=1)).all()
    assert (bar["taker"] <= bar["volume"] * (1 + 1e-9)).all()


def test_tradable_hours_have_prices_for_every_pair(market):
    closes = market.loc[market["tradable"], [c for c in market if c.endswith("_close")]]
    assert closes.notna().all().all()


def test_missing_share_is_within_the_limit(market):
    limit = load_all()["data"]["quality"]["max_missing_fraction"]
    since_listing = market[market["open_time"] >= market.loc[market["XRPUSDT_close"].notna(), "open_time"].min()]
    assert since_listing["XRPUSDT_close"].isna().mean() < limit


def test_three_pairs_agree_with_each_other(market):
    implied = market["XRPUSDT_close"] / market["BTCUSDT_close"]
    assert (implied / market["XRPBTC_close"] - 1).abs().quantile(0.999) < 0.01


@pytest.mark.parametrize("asset", ["btc", "xrp"])
def test_onchain_waits_at_least_a_day_after_the_day_ends(asset):
    table = load(f"onchain_{asset}")
    assert (table["available_at"] - table["time"] >= pd.Timedelta("48h")).all()
    assert np.isfinite(table["CapMVRVCur"].dropna()).all()


@pytest.mark.parametrize("symbol", ["BTCUSDT", "XRPUSDT"])
def test_open_interest_is_positive_and_unique(symbol):
    table = load(f"open_interest_{symbol}")
    assert (table["open_interest"] > 0).all()
    assert table["time"].is_unique
