"""List, download, verify and parse files from the Binance public archive."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from datetime import datetime

import pandas as pd

from src.data.raw_store import Fetcher, RawFileConflict, RawStore

LISTING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DOWNLOAD = "https://data.binance.vision"
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
    "trades", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]  # fmt: skip
COLUMNS = {
    "klines": KLINE_COLUMNS,
    "premium_index": KLINE_COLUMNS,
    "funding_rate": ["calc_time", "funding_interval_hours", "last_funding_rate"],
    "metrics": [
        "create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
        "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
        "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
    ],
    "agg_trades": [
        "trade_id", "price", "quantity", "first_id", "last_id", "time", "buyer_is_maker", "best_match",
    ],
}  # fmt: skip
TIME_COLUMN = {
    "klines": "open_time",
    "premium_index": "open_time",
    "funding_rate": "calc_time",
    "metrics": "create_time",
    "agg_trades": "time",
}


def prefix(dataset: str, symbol: str, timeframe: str | None = None) -> str:
    return {
        "klines": f"data/spot/monthly/klines/{symbol}/{timeframe}/",
        "premium_index": f"data/futures/um/monthly/premiumIndexKlines/{symbol}/{timeframe}/",
        "funding_rate": f"data/futures/um/monthly/fundingRate/{symbol}/",
        "metrics": f"data/futures/um/daily/metrics/{symbol}/",
        "agg_trades": f"data/spot/daily/aggTrades/{symbol}/",
    }[dataset]


def list_keys(fetcher: Fetcher, key_prefix: str) -> list[str]:
    keys: list[str] = []
    marker = ""
    while True:
        params = {"delimiter": "/", "prefix": key_prefix, "marker": marker}
        page = fetcher.get(LISTING, params).decode()
        found = re.findall(r"<Key>([^<]+)</Key>", page)
        keys += found
        if "<IsTruncated>true" not in page or not found:
            return [k for k in keys if k.endswith(".zip")]
        marker = found[-1]


def period_of(key: str) -> pd.Period:
    """The month or day a file covers, taken from its name."""
    text = re.search(r"(\d{4}-\d{2}(?:-\d{2})?)\.zip$", key).group(1)
    return pd.Period(text, freq="D" if text.count("-") == 2 else "M")


def in_range(key: str, start: datetime, end: datetime) -> bool:
    """True if the file overlaps [start, end)."""
    period = period_of(key)
    first, after = (t.tz_localize("UTC") for t in (period.start_time, (period + 1).start_time))
    return first < end and after > start


def download(fetcher: Fetcher, store: RawStore, key: str, **details: str | None) -> None:
    relative = key.replace("data/", "binance/", 1)
    if store.has(relative):
        return
    url = f"{DOWNLOAD}/{key}"
    content = fetcher.get(url)
    published = fetcher.get(url + ".CHECKSUM").decode().split()[0]
    if hashlib.sha256(content).hexdigest() != published:
        raise RawFileConflict(f"{key} does not match the checksum published by Binance")
    store.save(relative, content, source="binance_archive", url=url, published_checksum_ok=True, **details)


def to_utc(values: pd.Series) -> pd.Series:
    """Parse text dates, milliseconds, or the microseconds used by spot files from 2025."""
    if not pd.api.types.is_numeric_dtype(values):
        return pd.to_datetime(values, utc=True, format="ISO8601").astype("datetime64[us, UTC]")
    microseconds = values.where(values >= 10**14, values * 1000)
    return pd.to_datetime(microseconds, unit="us", utc=True).astype("datetime64[us, UTC]")


def parse(content: bytes, dataset: str) -> pd.DataFrame:
    """Read one archive. Some files have a header row and some do not."""
    columns = COLUMNS[dataset]
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        (name,) = archive.namelist()
        text = archive.read(name)
    first = text.split(b"\n", 1)[0].decode().strip().split(",")
    has_header = not re.match(r"^\d", first[0])
    if len(first) != len(columns):
        raise ValueError(f"{dataset}: expected {len(columns)} columns, found {len(first)}")
    if has_header and first[0] != columns[0] and dataset != "agg_trades":
        raise ValueError(f"{dataset}: unexpected header {first}")
    frame = pd.read_csv(io.BytesIO(text), names=columns, header=0 if has_header else None)
    for column in {TIME_COLUMN[dataset], "close_time"} & set(columns):
        frame[column] = to_utc(frame[column])
    return frame.drop(columns="ignore", errors="ignore")
