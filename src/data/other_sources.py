"""Coin Metrics (GitHub and community API), Yahoo Finance and Bitstamp."""

from __future__ import annotations

import io
import json
from datetime import datetime

import pandas as pd

from src.data.raw_store import Fetcher, RawStore

COINMETRICS_API = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
COINMETRICS_RAW = "https://raw.githubusercontent.com/coinmetrics/data"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart"
BITSTAMP = "https://www.bitstamp.net/api/v2/ohlc"
BINANCE_API = "https://api.binance.com/api/v3/exchangeInfo"


def github_path(vintage: str, asset: str) -> str:
    return f"coinmetrics/github/{vintage}/{asset}.csv"


def api_path(snapshot: str, asset: str) -> str:
    return f"coinmetrics/api/{snapshot}/{asset}.json"


def download_github(fetcher: Fetcher, store: RawStore, vintage: str, commit: str, asset: str) -> None:
    relative = github_path(vintage, asset)
    if not store.has(relative):
        url = f"{COINMETRICS_RAW}/{commit}/csv/{asset}.csv"
        store.save(
            relative, fetcher.get(url), source="coinmetrics_github", url=url,
            instrument=asset, dataset="onchain", timeframe="1d", licence="CC BY-NC 4.0",
        )  # fmt: skip


def download_onchain_api(
    fetcher: Fetcher, store: RawStore, snapshot: str, asset: str, metrics: list[str], end: datetime
) -> None:
    """Store every page unchanged, as a JSON list of responses."""
    relative = api_path(snapshot, asset)
    if store.has(relative):
        return
    params = {
        "assets": asset, "metrics": ",".join(metrics), "frequency": "1d", "page_size": 10000,
        "start_time": "2009-01-01", "end_time": end.strftime("%Y-%m-%d"), "end_inclusive": "false",
    }  # fmt: skip
    pages, url, query = [], COINMETRICS_API, params
    while url:
        page = json.loads(fetcher.get(url, query))
        pages.append(page)
        url, query = page.get("next_page_url"), None
    store.save(
        relative, json.dumps(pages).encode(), source="coinmetrics_community_api", url=COINMETRICS_API,
        instrument=asset, dataset="onchain", timeframe="1d",
    )  # fmt: skip


def parse_onchain_api(content: bytes) -> pd.DataFrame:
    frame = pd.DataFrame([row for page in json.loads(content) for row in page["data"]])
    frame["time"] = pd.to_datetime(frame["time"], utc=True).astype("datetime64[us, UTC]")
    values = [c for c in frame if c not in ("asset", "time") and "-status" not in c]
    frame[values] = frame[values].apply(pd.to_numeric)
    return frame[["time", *values]].sort_values("time", ignore_index=True)


def parse_onchain_github(content: bytes) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(content), low_memory=False)
    frame["time"] = pd.to_datetime(frame["time"], utc=True).astype("datetime64[us, UTC]")
    return frame


def download_yahoo(
    fetcher: Fetcher, store: RawStore, snapshot: str, symbol: str, start: datetime, end: datetime
) -> None:
    relative = f"yahoo/{snapshot}/{symbol}_1d.json"
    if not store.has(relative):
        params = {
            "interval": "1d", "period1": int(start.timestamp()), "period2": int(end.timestamp()) - 1
        }  # fmt: skip
        url = f"{YAHOO}/{symbol}"
        store.save(
            relative, fetcher.get(url, params), source="yahoo_finance", url=url,
            instrument=symbol, dataset="cross_check", timeframe="1d",
        )  # fmt: skip


def parse_yahoo(content: bytes) -> pd.DataFrame:
    result = json.loads(content)["chart"]["result"][0]
    frame = pd.DataFrame(result["indicators"]["quote"][0])
    frame.insert(0, "time", pd.to_datetime(result["timestamp"], unit="s", utc=True))
    frame["time"] = frame["time"].astype("datetime64[us, UTC]")
    return frame


def download_bitstamp(
    fetcher: Fetcher, store: RawStore, snapshot: str, pair: str, start: datetime, end: datetime
) -> None:
    """Hourly bars, 1000 per request, stored unchanged as a JSON list of responses."""
    relative = f"bitstamp/{snapshot}/{pair}_1h.json"
    if store.has(relative):
        return
    pages, cursor, stop = [], int(start.timestamp()), int(end.timestamp())
    while cursor < stop:
        params = {"step": 3600, "limit": 1000, "start": cursor}
        pages.append(json.loads(fetcher.get(f"{BITSTAMP}/{pair}/", params)))
        cursor += 1000 * 3600
    store.save(
        relative, json.dumps(pages).encode(), source="bitstamp", url=f"{BITSTAMP}/{pair}/",
        instrument=pair, dataset="cross_check", timeframe="1h",
    )  # fmt: skip


def parse_bitstamp(content: bytes, end: datetime) -> pd.DataFrame:
    frame = pd.DataFrame([bar for page in json.loads(content) for bar in page["data"]["ohlc"]])
    frame = frame.apply(pd.to_numeric).rename(columns={"timestamp": "time"})
    frame["time"] = pd.to_datetime(frame["time"], unit="s", utc=True).astype("datetime64[us, UTC]")
    frame = frame[frame["time"] < end].drop_duplicates("time")
    return frame.sort_values("time", ignore_index=True)


def download_exchange_info(fetcher: Fetcher, store: RawStore, snapshot: str, symbols: list[str]) -> None:
    relative = f"binance/exchange_info/{snapshot}.json"
    if not store.has(relative):
        params = {"symbols": json.dumps(symbols, separators=(",", ":"))}
        store.save(
            relative, fetcher.get(BINANCE_API, params), source="binance_api", url=BINANCE_API,
            instrument=",".join(symbols), dataset="exchange_info", timeframe=None,
        )  # fmt: skip
