import io
import json
import zipfile
from datetime import datetime, timezone

import pandas as pd
import pytest

from src.data import binance_archive as ba
from src.data.coverage import coverage, effective_spread_bps
from src.data.other_sources import parse_onchain_api
from src.data.raw_store import RawFileConflict, RawStore


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def zipped(text):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("file.csv", text)
    return buffer.getvalue()


@pytest.fixture
def store(tmp_path):
    return RawStore(tmp_path, "raw", "meta")


def test_raw_files_are_write_once(store, tmp_path):
    store.save("a/x.bin", b"one", source="s")
    store.save("a/x.bin", b"one", source="s")
    with pytest.raises(RawFileConflict, match="different content"):
        store.save("a/x.bin", b"two", source="s")
    assert store.path("a/x.bin").read_bytes() == b"one"
    assert RawStore(tmp_path, "raw", "meta").has("a/x.bin")


def test_changed_or_missing_raw_file_is_detected(store):
    store.save("x.bin", b"one", source="s")
    path = store.path("x.bin")
    path.chmod(0o644)
    path.write_bytes(b"tampered")
    with pytest.raises(RawFileConflict, match="checksum"):
        store.has("x.bin")
    path.unlink()
    with pytest.raises(RawFileConflict, match="missing"):
        store.has("x.bin")


class FakeFetcher:
    def __init__(self, content, checksum):
        self.content, self.checksum = content, checksum

    def get(self, url, params=None):
        return self.checksum.encode() if url.endswith(".CHECKSUM") else self.content


def test_download_with_wrong_checksum_is_not_stored(store):
    with pytest.raises(RawFileConflict, match="published by Binance"):
        ba.download(FakeFetcher(b"data", "0" * 64 + "  f.zip"), store, "data/spot/f-2024-01.zip")
    assert store.records == {} and not store.raw.exists()


def test_files_with_and_without_header_and_both_time_units_agree():
    row = "2.0,2.1,1.9,2.05,10,{close},20,5,4,8,0"
    old = "1735689600000," + row.format(close=1735693199999)
    new = "1735689600000000," + row.format(close=1735693199999999)
    header = "open_time,open,high,low,close,volume,close_time,quote_volume,count,tb,tbq,ignore\n"
    frames = [ba.parse(zipped(t), "klines") for t in (old, new, header + old)]
    for frame in frames:
        assert frame["open_time"].iloc[0] == pd.Timestamp("2025-01-01", tz="UTC")
        assert frame["close"].iloc[0] == 2.05
        assert "ignore" not in frame


def test_unexpected_layout_is_refused():
    with pytest.raises(ValueError, match="columns"):
        ba.parse(zipped("1,2,3"), "klines")


def test_file_range_filter():
    start, end = utc(2018, 5, 1), utc(2026, 12, 1)
    assert ba.in_range("d/X-1h-2018-05.zip", start, end)
    assert ba.in_range("d/X-1h-2026-11.zip", start, end)
    assert not ba.in_range("d/X-1h-2018-04.zip", start, end)
    assert not ba.in_range("d/X-metrics-2026-12-01.zip", start, end)


def test_coverage_counts_gaps_and_duplicates():
    grid = pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC")
    times = pd.Series(grid.delete([3, 4, 7]).append(grid[:1]))
    result = coverage(times, "1h", utc(2024, 1, 1, 10))
    assert (result["missing"], result["gaps"], result["longest_gap"]) == (3, 2, 2)
    assert result["duplicates"] == 1
    assert result["completeness"] == pytest.approx(0.7)


def test_late_stamps_are_not_gaps():
    times = pd.Series(pd.to_datetime(["2024-01-01 00:00:00.004", "2024-01-01 08:00:00.000"], utc=True))
    assert coverage(times, "8h", utc(2024, 1, 1, 16))["missing"] == 0


def test_effective_spread_uses_only_quick_side_changes():
    trades = pd.DataFrame(
        {
            "time": pd.to_datetime([0, 0.1, 0.2, 9.0], unit="s", utc=True),
            "price": [100.0, 100.1, 100.1, 100.0],
            "buyer_is_maker": [True, False, False, True],
        }
    )
    spread = effective_spread_bps(trades, 1.0)
    assert spread.tolist() == [pytest.approx(0.1 / 100.05 * 1e4)]


def test_onchain_api_parsing_drops_status_fields():
    page = {"data": [{"asset": "btc", "time": "2024-01-01T00:00:00.000000000Z", "M": "1.5", "M-status": "flash"}]}
    frame = parse_onchain_api(json.dumps([page]).encode())
    assert list(frame.columns) == ["time", "M"]
    assert frame["M"].iloc[0] == 1.5
