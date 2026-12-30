"""Phase 02: download, verify and describe the raw data. Safe to re-run: stored files are kept."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import binance_archive as ba
from src.data import other_sources as other
from src.data.coverage import coverage, effective_spread_bps
from src.data.raw_store import Fetcher, RawStore
from src.utils.config import load_all
from src.utils.run_context import RunContext

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
GRID_STEP = {"15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D", "5m": "5min", "8h": "8h"}
PERPETUALS = ["BTCUSDT", "XRPUSDT"]


def archive_series(cfg: dict) -> list[dict]:
    """Every Binance series to download, with the grid its timestamps should follow."""
    data = cfg["data"]
    series = [
        {"dataset": "klines", "instrument": s, "timeframe": t}
        for s in data["datasets"]["ohlcv"]["instruments"]
        for t in data["timeframes"]
    ]
    base = cfg["project"]["research"]["base_timeframe"]
    for symbol in PERPETUALS:
        series += [
            {"dataset": "premium_index", "instrument": symbol, "timeframe": base},
            {"dataset": "funding_rate", "instrument": symbol, "timeframe": "8h"},
            {"dataset": "metrics", "instrument": symbol, "timeframe": "5m"},
        ]
    return series


def run_all(jobs: list[Callable[[], None]], workers: int, ctx: RunContext) -> None:
    """Run every job, then fail if any failed, so one error does not hide the others."""
    errors, done = [], 0
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(job) for job in jobs]
        for future in futures:
            try:
                future.result()
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
            done += 1
            if done % 1000 == 0:
                ctx.logger.info("%d of %d downloads finished", done, len(jobs))
    if errors:
        raise RuntimeError(f"{len(errors)} of {len(jobs)} downloads failed; first: {errors[:3]}")


def download_everything(ctx: RunContext, cfg: dict, store: RawStore) -> dict[tuple, list[str]]:
    data = cfg["data"]
    acq = data["acquisition"]
    fetcher = Fetcher(acq["request_timeout_seconds"], acq["max_retries"], acq["backoff_seconds"])
    start = datetime.fromisoformat(data["download_from_utc"])
    end = datetime.fromisoformat(data["sample"]["end_utc"])
    workers, snapshot = acq["parallel_downloads"], acq["snapshot"]

    series = archive_series(cfg)
    prefixes = [ba.prefix(s["dataset"], s["instrument"], s["timeframe"]) for s in series]
    with ThreadPoolExecutor(workers) as pool:
        listings = list(pool.map(partial(ba.list_keys, fetcher), prefixes))

    jobs: list[Callable[[], None]] = []
    keys: dict[tuple, list[str]] = {}
    for spec, listed in zip(series, listings, strict=True):
        wanted = [k for k in listed if ba.in_range(k, start, end)]
        if not wanted:
            raise RuntimeError(f"The archive lists no files for {spec}")
        keys[tuple(spec.values())] = wanted
        jobs += [partial(ba.download, fetcher, store, k, **spec) for k in wanted]
    for symbol in data["cost_evidence"]["instruments"]:
        for date in data["cost_evidence"]["dates"]:
            key = f"{ba.prefix('agg_trades', symbol)}{symbol}-aggTrades-{date}.zip"
            spec = {"dataset": "agg_trades", "instrument": symbol, "timeframe": None}
            jobs.append(partial(ba.download, fetcher, store, key, **spec))

    onchain = data["datasets"]["onchain"]
    for asset in onchain["assets"]:
        metrics = onchain["metrics"]["both"] + (onchain["metrics"]["btc_only"] if asset == "btc" else [])
        jobs.append(partial(other.download_onchain_api, fetcher, store, snapshot, asset, metrics, end))
        for vintage, commit in data["sources"]["coinmetrics_github"]["vintages"].items():
            jobs.append(partial(other.download_github, fetcher, store, vintage, commit, asset))
    for symbol in ("BTC-USD", "XRP-USD"):
        jobs.append(partial(other.download_yahoo, fetcher, store, snapshot, symbol, start, end))
    for pair in ("btcusd", "xrpusd"):
        jobs.append(partial(other.download_bitstamp, fetcher, store, snapshot, pair, start, end))
    symbols = data["datasets"]["ohlcv"]["instruments"]
    jobs.append(partial(other.download_exchange_info, fetcher, store, snapshot, symbols))

    ctx.logger.info("%d files requested (stored files are verified, not downloaded again)", len(jobs))
    run_all(jobs, workers, ctx)
    return keys


def read_archive(store: RawStore, key: str, dataset: str) -> pd.DataFrame:
    return ba.parse(store.path(key.replace("data/", "binance/", 1)).read_bytes(), dataset)


def consolidate_archive(
    cfg: dict, store: RawStore, interim: Path, keys: dict[tuple, list[str]], end: datetime
) -> tuple[list[dict], dict[str, dict]]:
    """Join each series into one Parquet file and measure its coverage. Values are not changed."""
    rows, per_file = [], {}
    for (dataset, instrument, timeframe), wanted in keys.items():
        time = ba.TIME_COLUMN[dataset]
        frames = []
        for key in wanted:
            frame = read_archive(store, key, dataset)
            per_file[key.replace("data/", "binance/", 1)] = {
                "row_count": len(frame),
                "start_utc": frame[time].min(),
                "end_utc": frame[time].max(),
            }
            frames.append(frame)
        joined = pd.concat(frames, ignore_index=True)
        joined = joined[joined[time] < end].sort_values(time, kind="stable", ignore_index=True)
        path = interim / dataset / f"{instrument}_{timeframe}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        joined.to_parquet(path, index=False)
        periods = pd.PeriodIndex([ba.period_of(k) for k in wanted])
        absent = pd.period_range(periods.min(), periods.max(), freq=periods.freq).difference(periods)
        rows.append(
            {
                "source": "binance_archive", "dataset": dataset, "instrument": instrument,
                "timeframe": timeframe, "files": len(wanted), "files_absent": len(absent),
                **coverage(joined[time], GRID_STEP[timeframe], end),
            }
        )  # fmt: skip
    return rows, per_file


def consolidate_others(
    cfg: dict, store: RawStore, interim: Path, end: datetime
) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    snapshot = cfg["data"]["acquisition"]["snapshot"]
    rows, onchain = [], {}
    for asset in cfg["data"]["datasets"]["onchain"]["assets"]:
        frame = other.parse_onchain_api(store.path(other.api_path(snapshot, asset)).read_bytes())
        onchain[asset] = frame
        path = interim / "onchain" / f"{asset}_1d.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        for metric in frame.columns.drop("time"):
            times = frame.loc[frame[metric].notna(), "time"].reset_index(drop=True)
            rows.append(
                {
                    "source": "coinmetrics_community_api", "dataset": f"onchain:{metric}",
                    "instrument": asset, "timeframe": "1d", "files": 1, "files_absent": 0,
                    **coverage(times, "1D", end),
                }
            )  # fmt: skip
    checks = [
        ("yahoo_finance", s, "1d", other.parse_yahoo(store.path(f"yahoo/{snapshot}/{s}_1d.json").read_bytes()))
        for s in ("BTC-USD", "XRP-USD")
    ] + [
        ("bitstamp", p, "1h", other.parse_bitstamp(store.path(f"bitstamp/{snapshot}/{p}_1h.json").read_bytes(), end))
        for p in ("btcusd", "xrpusd")
    ]
    for source, instrument, timeframe, frame in checks:
        path = interim / "cross_check" / f"{source}_{instrument}_{timeframe}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        times = frame.loc[frame["close"].notna(), "time"].reset_index(drop=True)
        rows.append(
            {
                "source": source, "dataset": "cross_check", "instrument": instrument,
                "timeframe": timeframe, "files": 1, "files_absent": 0,
                **coverage(times, GRID_STEP[timeframe], end),
            }
        )  # fmt: skip
    return rows, onchain


def compare_vintages(cfg: dict, store: RawStore, onchain: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """How far each older published version differs from today's API values, day by day."""
    rows = []
    for asset, current in onchain.items():
        now = current.set_index("time")
        for vintage in cfg["data"]["sources"]["coinmetrics_github"]["vintages"]:
            old = other.parse_onchain_github(store.path(other.github_path(vintage, asset)).read_bytes())
            old = old.set_index("time")
            for metric in now.columns.intersection(old.columns).drop("AssetEODCompletionTime"):
                pair = pd.concat([old[metric], now[metric]], axis=1, keys=["old", "new"]).dropna()
                scale = pair.abs().max(axis=1).replace(0, np.nan)
                difference = ((pair["new"] - pair["old"]).abs() / scale).fillna(0)
                changed = difference > 0.001
                rows.append(
                    {
                        "asset": asset, "metric": metric, "vintage": vintage, "days": len(pair),
                        "share_changed_over_0.1pct": changed.mean(),
                        "median_change_where_changed": difference[changed].median(),
                        "p99_change": difference.quantile(0.99), "max_change": difference.max(),
                        "last_changed_day": pair.index[changed].max() if changed.any() else pd.NaT,
                    }
                )  # fmt: skip
    return pd.DataFrame(rows)


def cost_evidence(cfg: dict, store: RawStore, interim: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spreads on sampled days and hourly liquidity by year. Development period only."""
    settings, execution = cfg["data"]["cost_evidence"], cfg["backtest"]["execution"]
    rows = []
    for symbol in settings["instruments"]:
        for date in settings["dates"]:
            key = f"{ba.prefix('agg_trades', symbol)}{symbol}-aggTrades-{date}.zip"
            trades = read_archive(store, key, "agg_trades")
            spread = effective_spread_bps(trades, settings["max_seconds_between_opposite_trades"])
            tick = cfg["backtest"]["exchange_filters"][symbol]["tick_size"]
            rows.append(
                {
                    "date": date, "instrument": symbol, "trades": len(trades), "spread_pairs": len(spread),
                    "median_spread_bps": spread.median(), "mean_spread_bps": spread.mean(),
                    "todays_tick_bps": tick / trades["price"].median() * 1e4,
                }
            )  # fmt: skip
    spreads = pd.DataFrame(rows)
    # Price moves between the paired trades pull the mean down when quotes are one wide tick apart,
    # so the larger of mean and median is used.
    spreads["spread_used_bps"] = spreads[["median_spread_bps", "mean_spread_bps"]].max(axis=1).clip(lower=0)
    wide = spreads.pivot(index="date", columns="instrument", values="spread_used_bps")
    routes = execution["routes"]
    fees = {r: sum(leg["fee_bps"] + leg["slippage_bps"] for leg in legs.values()) for r, legs in routes.items()}
    costs = pd.DataFrame(
        {
            "via_usdt_bps": fees["via_usdt"] + (wide["BTCUSDT"] + wide["XRPUSDT"]) / 2,
            "direct_bps": fees["direct"] + wide["XRPBTC"] / 2,
        }
    )
    test_start = development_end(cfg)
    volumes = []
    for symbol in ("XRPUSDT", "XRPBTC"):
        bars = pd.read_parquet(interim / "klines" / f"{symbol}_1h.parquet", columns=["open_time", "volume"])
        bars = bars[bars["open_time"] < test_start]
        for year, group in bars.groupby(bars["open_time"].dt.year)["volume"]:
            volumes.append(
                {
                    "instrument": symbol, "year": year, "median_hourly_xrp": group.median(),
                    "p05_hourly_xrp": group.quantile(0.05),
                    "order_share_of_median_hour": settings["order_size_xrp"] / group.median(),
                }
            )  # fmt: skip
    return spreads.merge(costs.reset_index(), on="date"), pd.DataFrame(volumes)


def development_end(cfg: dict) -> pd.Timestamp:
    start, end = (pd.Timestamp(cfg["data"]["sample"][k]) for k in ("start_utc", "end_utc"))
    return start + (end - start) * cfg["project"]["splits"]["development_fraction"]


def style(ax: plt.Axes, grid_axis: str) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw_figures(ctx: RunContext, table: pd.DataFrame, costs: pd.DataFrame, sample_start: datetime) -> None:
    onchain_shown = {"onchain:CapMVRVCur", "onchain:AdrActCnt", "onchain:FlowInExNtv"}
    is_shown = table["dataset"].isin(["premium_index", "funding_rate", "metrics", "cross_check", *onchain_shown])
    is_shown |= (table["dataset"] == "klines") & (table["timeframe"] == "1h")
    shown = table[is_shown].iloc[::-1]
    names = {
        "klines": "spot prices", "premium_index": "futures premium", "funding_rate": "funding rate",
        "metrics": "open interest", "cross_check": "cross-check", "onchain:CapMVRVCur": "MVRV",
        "onchain:AdrActCnt": "active addresses", "onchain:FlowInExNtv": "exchange inflow",
    }  # fmt: skip
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(shown) + 1.4))
    for i, row in enumerate(shown.itertuples()):
        ax.barh(i, row.end_utc - row.start_utc, left=row.start_utc, height=0.55, color=BLUE)
        ax.annotate(
            f"{row.completeness:.2%}", (row.end_utc, i), xytext=(6, 0), textcoords="offset points",
            va="center", fontsize=8.5, color=MUTED,
        )  # fmt: skip
    ax.set_yticks(range(len(shown)), [f"{r.instrument.upper()}  {names[r.dataset]}" for r in shown.itertuples()])
    ax.axvline(sample_start, color=INK, linewidth=1)
    ax.annotate(
        "study sample starts", (sample_start, len(shown) - 0.35), xytext=(5, 0),
        textcoords="offset points", fontsize=8.5, color=INK, va="bottom",
    )  # fmt: skip
    ax.set_ylim(-0.6, len(shown) + 0.3)
    style(ax, "x")
    ax.set_title("Data coverage, with share of expected timestamps present", loc="left", fontsize=12, color=INK)
    fig.savefig(ctx.figures / "data_coverage.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    routes = costs.drop_duplicates("date").sort_values("date")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(routes))
    for column, label, color in (("via_usdt_bps", "Through USDT", BLUE), ("direct_bps", "Direct XRPBTC", ORANGE)):
        ax.plot(x, routes[column], color=color, linewidth=2, marker="o", markersize=8, label=label)
        ax.annotate(
            f"{label}, {routes[column].iloc[-1]:.0f}", (len(routes) - 1, routes[column].iloc[-1]),
            xytext=(10, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK,
        )  # fmt: skip
    ax.set_xticks(x, routes["date"])
    ax.set_xlim(-0.3, len(routes) + 0.6)
    ax.set_ylim(0, None)
    ax.set_ylabel("basis points", color=MUTED, fontsize=9)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    style(ax, "y")
    ax.set_title(
        "One-way switching cost on sampled days (spread estimated, fee and slippage assumed)",
        loc="left", fontsize=12, color=INK,
    )  # fmt: skip
    fig.savefig(ctx.figures / "cost_by_route.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def md_table(frame: pd.DataFrame, formats: dict[str, str]) -> str:
    def cell(column: str, value: object) -> str:
        if pd.isna(value):
            return "-"
        if isinstance(value, pd.Timestamp):
            return value.strftime("%Y-%m-%d")
        return format(value, formats[column]) if column in formats else str(value)

    lines = ["| " + " | ".join(c.replace("_", " ") for c in frame) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(c, v) for c, v in zip(frame, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def write_reports(
    ctx: RunContext, store: RawStore, table: pd.DataFrame, revisions: pd.DataFrame,
    costs: pd.DataFrame, volumes: pd.DataFrame, development_until: pd.Timestamp,
) -> None:  # fmt: skip
    columns = ["dataset", "instrument", "timeframe", "start_utc", "end_utc", "row_count",
               "duplicates", "missing", "longest_gap", "files_absent", "completeness"]  # fmt: skip
    formats = {"completeness": ".3%", "row_count": ",", "missing": ","}
    parts = ["# Data availability report", "Missing counts are grid timestamps between the first observation and the sample end."]
    for source, group in table.groupby("source", sort=False):
        parts += [f"## {source}", md_table(group[columns], formats)]
    parts += [
        "## Not available",
        "- Liquidations for the sample period.\n- Exchange flows for XRP.\n- Order book history before 2023. "
        "Later book depth exists in the archive but was not downloaded, because version 1 does not use it.",
    ]
    (ctx.reports / "data_availability_report.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")

    pct = dict.fromkeys(["share_changed_over_0.1pct", "median_change_where_changed", "p99_change", "max_change"], ".2%")
    (ctx.reports / "onchain_revisions.md").write_text(
        "# On-chain revisions\n\nEach row compares an older published file with the values the API returned for this run.\n\n"
        + md_table(revisions, pct) + "\n",
        encoding="utf-8",
    )  # fmt: skip
    bps = {"median_spread_bps": ".2f", "mean_spread_bps": ".2f", "todays_tick_bps": ".2f", "spread_used_bps": ".2f", "via_usdt_bps": ".1f",
           "direct_bps": ".1f", "trades": ",", "spread_pairs": ","}  # fmt: skip
    volume_formats = {"median_hourly_xrp": ",.0f", "p05_hourly_xrp": ",.0f", "order_share_of_median_hour": ".2%"}
    (ctx.reports / "cost_evidence.md").write_text(
        f"# Trading cost evidence\n\nOnly data before {development_until:%Y-%m-%d} are used.\n\n"
        "Spreads come from quick consecutive trades on opposite sides; the larger of mean and median is used. They describe small trades on a few "
        "ordinary days, not a stressed market. Fee and slippage are the configured assumptions. "
        "`todays tick` is the current tick size at that day's price; the tick may have differed then.\n\n"
        + md_table(costs, bps)
        + "\n\n## Hourly volume against a 10,000 XRP order\n\n" + md_table(volumes, volume_formats) + "\n",
        encoding="utf-8",
    )  # fmt: skip

    records = list(store.records.values())
    size = sum(r["bytes"] for r in records) / 1e6
    checked = sum(bool(r.get("published_checksum_ok")) for r in records)
    core = table[table["dataset"].isin(["klines", "onchain:CapMVRVCur", "onchain:AdrActCnt"])]
    unstable = revisions[revisions["share_changed_over_0.1pct"] > 0.01]
    names = ", ".join(sorted({f"{r.asset} {r.metric}" for r in unstable.itertuples()})) or "none"
    duplicated = table[table["duplicates"] > 0]
    repeats = "; ".join(f"{r.dataset} {r.instrument}: {r.duplicates:,}" for r in duplicated.itertuples()) or "none"
    worst = core.loc[core["completeness"].idxmin()]
    mean_costs = costs.drop_duplicates("date")[["via_usdt_bps", "direct_bps"]].mean()
    report = f"""# Phase 02 report: data audit and acquisition

## Actual observations

- {len(records):,} raw files are stored ({size:,.0f} MB). {checked:,} came from the Binance archive and match the
  checksum published with each file. The others have no published checksum; their own hash was recorded.
- The least complete core series is {worst["dataset"]} {worst["instrument"]} {worst["timeframe"]}:
  {worst["completeness"]:.3%} of expected timestamps, longest gap {worst["longest_gap"]} bars.
- On-chain metrics whose published history changed on more than 1% of days: {names}.
- Repeated timestamps, kept as downloaded: {repeats}.
- Full tables: `data_availability_report.md`, `onchain_revisions.md` and `cost_evidence.md`.

## Calculated metrics

- Average one-way cost on the sampled days: {mean_costs["via_usdt_bps"]:.1f} bps through USDT and
  {mean_costs["direct_bps"]:.1f} bps directly. The configured base case is {assumed(ctx, None):g} and {assumed(ctx, "direct"):g} bps.
- Completeness compares rounded timestamps with a regular grid up to the sample end.

## Assumptions

- Fees of 10 bps per leg and slippage of 2 bps per leg are assumed, not measured.
- The Coin Metrics API is assumed to carry the same non-commercial licence as the GitHub files.

## Hypotheses

None was tested. No return, feature or forecast was computed.

## Unavailable information

- Liquidations, XRP exchange flows, and order book history before 2023.
- On-chain values as first published before March 2026: the public file history starts there.
- The user's own fee tier.

## Limitations and unresolved issues

- The interim files contain the test period. No price statistic or chart of that period was produced.
  Phase 03 separates the partitions.
- Gaps were counted, not filled or explained. That is Phase 03.
- Spread estimates rest on {costs["date"].nunique()} days.

## Reproduction

```bash
python run_phase.py --phase 2 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```

Stored files are verified against their recorded hashes and not downloaded again. Sources that can revise
history are kept under the snapshot name in `configs/data_config.yaml`.
"""
    (ctx.reports / "phase_report.md").write_text(report, encoding="utf-8")


def assumed(ctx: RunContext, route: str | None) -> float:
    from src.utils.config import one_way_rotation_cost_bps

    return one_way_rotation_cost_bps(load_all(ctx.root)["backtest"], route)


def main(ctx: RunContext) -> None:
    cfg = load_all(ctx.root)
    storage = cfg["data"]["storage"]
    end = datetime.fromisoformat(cfg["data"]["sample"]["end_utc"])
    store = RawStore(ctx.root, storage["raw"], storage["metadata"])
    interim = ctx.root / storage["interim"]

    keys = download_everything(ctx, cfg, store)
    ctx.logger.info("Downloads complete: %d raw files", len(store.records))
    archive_rows, per_file = consolidate_archive(cfg, store, interim, keys, end)
    other_rows, onchain = consolidate_others(cfg, store, interim, end)
    table = pd.DataFrame(archive_rows + other_rows)
    revisions = compare_vintages(cfg, store, onchain)
    costs, volumes = cost_evidence(cfg, store, interim)
    ctx.logger.info("Consolidated %d series", len(table))

    files = pd.DataFrame(store.records.values()).set_index("path")
    files = files.join(pd.DataFrame.from_dict(per_file, orient="index")).reset_index()
    files.to_csv(ctx.root / storage["metadata"] / "raw_files.csv", index=False)
    table.to_csv(ctx.root / storage["metadata"] / "dataset_coverage.csv", index=False)
    for name, frame in (("dataset_coverage", table), ("onchain_revisions", revisions),
                        ("cost_evidence", costs), ("hourly_volume", volumes)):  # fmt: skip
        frame.to_csv(ctx.outputs / f"{name}.csv", index=False)
    info = json.loads(store.path(f"binance/exchange_info/{cfg['data']['acquisition']['snapshot']}.json").read_bytes())
    (ctx.outputs / "exchange_filters.json").write_text(
        json.dumps({s["symbol"]: s["filters"] for s in info["symbols"]}, indent=2) + "\n", encoding="utf-8"
    )
    draw_figures(ctx, table, costs, datetime.fromisoformat(cfg["data"]["sample"]["start_utc"]))
    write_reports(ctx, store, table, revisions, costs, volumes, development_end(cfg))
