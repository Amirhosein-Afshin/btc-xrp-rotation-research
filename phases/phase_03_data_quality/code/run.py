"""Phase 03: clean the data, record every correction and separate the test partition.

Prices of the test partition are cleaned by the same rules, but only issue counts are reported
for it. No return, price or chart of that period is written anywhere.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.preprocessing import clean
from src.utils.config import load_all
from src.utils.run_context import RunContext
from src.validation.boundary import fix_boundary

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
SPOT = ["BTCUSDT", "XRPUSDT", "XRPBTC", "ETHUSDT"]
PERPETUALS = ["BTCUSDT", "XRPUSDT"]
BITSTAMP = {"BTCUSDT": "btcusd", "XRPUSDT": "xrpusd"}


class CorrectionLog:
    """Every rule that was applied, with the affected times, including rules that found nothing."""

    def __init__(self) -> None:
        self.entries: list[dict] = []

    def __call__(self, rule: str, series: str, times: pd.Series, action: str, reason: str) -> None:
        self.entries.append(
            {"rule": rule, "series": series, "times": pd.DatetimeIndex(times), "action": action, "reason": reason}
        )

    def summary(self, boundary: pd.Timestamp) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "rule": e["rule"], "series": e["series"],
                    "development": int((e["times"] < boundary).sum()),
                    "test": int((e["times"] >= boundary).sum()),
                    "action": e["action"], "reason": e["reason"],
                }
                for e in self.entries
            ]
        )  # fmt: skip

    def detail(self) -> pd.DataFrame:
        parts = [pd.DataFrame({"rule": e["rule"], "series": e["series"], "time": e["times"]}) for e in self.entries]
        return pd.concat([p for p in parts if len(p)], ignore_index=True)


def build_tables(cfg: dict, interim: Path, log: CorrectionLog) -> dict[str, pd.DataFrame]:
    data = cfg["data"]
    start, end = pd.Timestamp(data["download_from_utc"]), pd.Timestamp(data["sample"]["end_utc"])
    bars = {s: pd.read_parquet(interim / "klines" / f"{s}_1h.parquet") for s in SPOT}
    tables = {"market_1h": clean.market_panel(bars, start, end, log)}
    availability = data["availability"]
    for symbol in PERPETUALS:
        tables[f"funding_{symbol}"] = clean.funding(pd.read_parquet(interim / "funding_rate" / f"{symbol}_8h.parquet"))
        raw_premium = pd.read_parquet(interim / "premium_index" / f"{symbol}_1h.parquet")
        tables[f"premium_{symbol}"] = clean.premium(raw_premium, symbol, log)
        tables[f"open_interest_{symbol}"] = clean.open_interest(
            pd.read_parquet(interim / "metrics" / f"{symbol}_5m.parquet"), symbol,
            availability["open_interest_lag_minutes"], data["quality"]["open_interest_jump"], log,
        )  # fmt: skip
    rule = availability["onchain"]
    for asset in ("btc", "xrp"):
        tables[f"onchain_{asset}"] = clean.onchain(
            pd.read_parquet(interim / "onchain" / f"{asset}_1d.parquet"), asset,
            rule["min_lag_hours"], rule["backfill_if_delay_exceeds_hours"],
            pd.Timestamp(rule["completion_times_valid_from_utc"]), log,
        )  # fmt: skip
    return tables


def save_partitions(root: Path, processed: Path, tables: dict, boundary: pd.Timestamp) -> pd.DataFrame:
    """Split by the time a value became available, so development holds nothing published later."""
    rows = []
    for name, table in tables.items():
        in_development = table["available_at"] <= boundary
        for partition, part in (("development", table[in_development]), ("test", table[~in_development])):
            path = processed / partition / f"{name}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            part.reset_index(drop=True).to_parquet(path, index=False)
            rows.append(
                {
                    "table": name, "partition": partition, "rows": len(part), "columns": len(part.columns),
                    "first_available_at": part["available_at"].min(), "last_available_at": part["available_at"].max(),
                    "path": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def gap_table(panel: pd.DataFrame, interim: Path) -> pd.DataFrame:
    """Runs of missing hours in the sample, and whether Bitstamp kept trading meanwhile."""
    listed = panel["open_time"] >= panel.loc[panel["XRPUSDT_close"].notna(), "open_time"].min()
    missing = panel.loc[listed & panel["XRPUSDT_close"].isna(), "open_time"]
    others = panel.loc[missing.index, [f"{s}_close" for s in SPOT]].isna().all(axis=1)
    volume = pd.read_parquet(interim / "cross_check" / "bitstamp_btcusd_1h.parquet").set_index("time")["volume"]
    ratio = np.log(panel["BTCUSDT_close"] / panel["XRPUSDT_close"])
    rows = []
    for _, run in missing.groupby((missing.diff() != pd.Timedelta("1h")).cumsum()):
        before, after = run.index[0] - 1, run.index[-1] + 1
        rows.append(
            {
                "from": run.iloc[0], "to": run.iloc[-1], "hours": len(run),
                "all_pairs_missing": bool(others[run.index].all()),
                "bitstamp_trading": bool((volume.reindex(run) > 0).all()),
                "relative_move_across_gap": ratio[after] - ratio[before],
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def outlier_table(cfg: dict, panel: pd.DataFrame, interim: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Large moves in development, compared with Bitstamp. For the test partition, only counts."""
    quality = cfg["data"]["quality"]
    boundary = pd.Timestamp(json.loads((interim.parents[1] / "data/metadata/partitions.json").read_text())["test_start"])
    found, test_counts = [], {}
    for symbol, pair in BITSTAMP.items():
        series = panel.set_index("open_time")
        table = clean.robust_outliers(
            series[f"{symbol}_open"], series[f"{symbol}_close"], quality["outlier_window_bars"], quality["outlier_robust_z"]
        )  # fmt: skip
        test_counts[symbol] = int((table.index >= boundary).sum())
        table = table[table.index < boundary]
        check = pd.read_parquet(interim / "cross_check" / f"bitstamp_{pair}_1h.parquet").set_index("time")
        table["bitstamp_log_return"] = np.log(check["close"] / check["open"]).reindex(table.index)
        distance = (table["log_return"] - table["bitstamp_log_return"]).abs()
        table["confirmed"] = distance <= table["log_return"].abs() / 2
        found.append(table.reset_index(names="open_time").assign(symbol=symbol))
    return pd.concat(found, ignore_index=True), test_counts


def cross_source(panel: pd.DataFrame, interim: Path) -> pd.DataFrame:
    """Hourly log differences between Binance and Bitstamp closes."""
    ours = panel.set_index("open_time")
    result = pd.DataFrame(index=ours.index)
    for symbol, pair in BITSTAMP.items():
        theirs = pd.read_parquet(interim / "cross_check" / f"bitstamp_{pair}_1h.parquet").set_index("time")["close"]
        result[symbol] = np.log(ours[f"{symbol}_close"] / theirs)
    result["ratio"] = result["BTCUSDT"] - result["XRPUSDT"]
    return result.dropna()


def synchronization(panel: pd.DataFrame) -> dict[str, float]:
    implied = panel["XRPUSDT_close"] / panel["BTCUSDT_close"]
    gap = (implied / panel["XRPBTC_close"] - 1).abs().dropna()
    prices = panel[[f"{s}_close" for s in SPOT]]
    listed = panel["open_time"] >= panel.loc[panel["XRPUSDT_close"].notna(), "open_time"].min()
    partly = prices[listed].isna().any(axis=1) & prices[listed].notna().any(axis=1)
    return {
        "hours_with_only_some_pairs": int(partly.sum()),
        "triangle_median": gap.median(),
        "triangle_p99": gap.quantile(0.99),
        "triangle_max": gap.max(),
        "triangle_hours_over_1pct": int((gap > 0.01).sum()),
    }


def quarterly_missing(tables: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Share of expected observations missing per quarter. Quarters before a series exists are empty."""
    panel = tables["market_1h"]
    series = {"Spot prices": (panel.loc[panel["XRPUSDT_close"].notna(), "open_time"], "1h")}
    for symbol in PERPETUALS:
        name = symbol[:3]
        series[f"{name} funding"] = (tables[f"funding_{symbol}"]["time"], "8h")
        series[f"{name} futures premium"] = (tables[f"premium_{symbol}"]["time"], "1h")
        series[f"{name} open interest"] = (tables[f"open_interest_{symbol}"]["time"], "5min")
    for asset in ("btc", "xrp"):
        table = tables[f"onchain_{asset}"]
        series[f"{asset.upper()} MVRV"] = (table.loc[table["CapMVRVCur"].notna(), "time"], "1D")
    columns = {}
    for name, (times, step) in series.items():
        grid = pd.date_range(max(start, times.min().ceil(step)), end, freq=step, inclusive="left")
        absent = pd.Series(~grid.isin(pd.DatetimeIndex(times)), index=grid)
        columns[name] = absent.groupby([grid.year, grid.quarter]).mean()
    return pd.DataFrame(columns).T.reindex(series)


def draw_coverage(ctx: RunContext, missing: pd.DataFrame, boundary: pd.Timestamp) -> None:
    ramp = LinearSegmentedColormap.from_list("blue", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])
    ramp.set_bad("#ffffff")
    percent = missing.to_numpy(dtype=float) * 100
    fig, ax = plt.subplots(figsize=(11, 4.4))
    image = ax.pcolormesh(np.ma.masked_invalid(percent), cmap=ramp, vmin=0, vmax=5, edgecolors="white", linewidth=1.5)
    for (row, column), value in np.ndenumerate(percent):
        if value >= 0.5:
            ax.text(column + 0.5, row + 0.5, f"{value:.0f}" if value >= 1 else f"{value:.1f}", ha="center",
                    va="center", fontsize=7.5, color="white" if value > 2 else INK)  # fmt: skip
    labels = [f"{y}" if q == 1 or i == 0 else "" for i, (y, q) in enumerate(missing.columns)]
    ax.set_xticks(np.arange(len(labels)) + 0.5, labels)
    ax.set_yticks(np.arange(len(missing)) + 0.5, missing.index)
    ax.invert_yaxis()
    position = list(missing.columns).index((boundary.year, boundary.quarter)) + (boundary.dayofyear / 90)
    ax.axvline(position, color=INK, linewidth=1.2)
    ax.annotate("test starts", (position, 0), xytext=(4, 5), textcoords="offset points", fontsize=8.5, color=INK)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, ax=ax, pad=0.01, extend="max")
    bar.set_label("% missing", color=MUTED, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0, labelsize=8.5)
    ax.set_title("Missing observations per quarter (white: series not available yet)", loc="left", fontsize=12, color=INK, pad=18)
    fig.savefig(ctx.figures / "missing_by_quarter.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_cross_source(ctx: RunContext, differences: pd.DataFrame) -> None:
    weekly = differences.resample("7D").median() * 100
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.axhline(0, color=GRID, linewidth=1)
    ax.plot(weekly.index, weekly["BTCUSDT"], color=BLUE, linewidth=2, label="BTC price")
    ax.plot(weekly.index, weekly["ratio"], color=ORANGE, linewidth=2, label="BTC/XRP ratio")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_ylabel("% difference, weekly median", color=MUTED, fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Binance minus Bitstamp, development period: prices drift with USDT, the ratio does not",
                 loc="left", fontsize=12, color=INK)  # fmt: skip
    fig.savefig(ctx.figures / "cross_source_difference.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def md_table(frame: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    formats = formats or {}

    def cell(column: str, value: object) -> str:
        if isinstance(value, pd.Timestamp):
            return value.strftime("%Y-%m-%d %H:%M")
        if isinstance(value, (bool, np.bool_)):
            return "yes" if value else "no"
        if pd.isna(value):
            return "-"
        return format(value, formats[column]) if column in formats else str(value)

    lines = ["| " + " | ".join(c.replace("_", " ") for c in frame) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(c, v) for c, v in zip(frame, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def write_reports(
    ctx: RunContext, boundary: pd.Timestamp, corrections: pd.DataFrame, gaps: pd.DataFrame,
    outliers: pd.DataFrame, test_outliers: dict[str, int], sync: dict[str, float],
    differences: pd.DataFrame, saved: pd.DataFrame, missing: pd.DataFrame,
) -> None:  # fmt: skip
    signed = {"relative_move_across_gap": "+.2%"}
    (ctx.reports / "missing_data_report.md").write_text(
        f"""# Missing data

Spot prices are missing for {gaps["hours"].sum()} hours in {len(gaps)} gaps. In {gaps["all_pairs_missing"].sum()} of them
all four pairs stopped together, and in {gaps["bitstamp_trading"].sum()} Bitstamp kept trading for the whole gap. That
pattern fits outages of Binance itself, not lost files.

The last column is the change in log(BTC/XRP) from the last close before to the first close after a gap. A
strategy could not have traded during it.

{md_table(gaps, signed)}

Nothing was filled. Features that need a full window will be missing after each gap.

## Largest quarterly shares, all series

{md_table(top_missing(missing), {"missing": ".1%"})}
""",
        encoding="utf-8",
    )
    counts = outliers.groupby("symbol")["confirmed"].agg(["size", "sum"])
    unconfirmed = outliers[~outliers["confirmed"]]
    largest = outliers.reindex(outliers["robust_z"].abs().sort_values(ascending=False).index).head(15)
    order = ["symbol", "open_time", "log_return", "bitstamp_log_return", "robust_z", "confirmed"]
    number = {"log_return": "+.3f", "bitstamp_log_return": "+.3f", "robust_z": "+.0f"}
    (ctx.reports / "outlier_report.md").write_text(
        f"""# Outliers

An hour is flagged if its return exceeds 12 times the typical move of the previous 168 hours. A flag is a
question, not an error. It is confirmed if Bitstamp's return for the same hour is within half its size.

| Pair | Flagged in development | Confirmed by Bitstamp | Flagged in test |
|---|---|---|---|
{chr(10).join(f"| {s} | {r['size']} | {r['sum']} | {test_outliers[s]} |" for s, r in counts.iterrows())}

No price was removed or changed. The test column is a count only.

## Not confirmed

{md_table(unconfirmed[order], number)}

## Largest confirmed and unconfirmed moves

{md_table(largest[order], number)}
""",
        encoding="utf-8",
    )
    (ctx.reports / "integrity_report.md").write_text(
        f"""# Integrity

Every rule is listed, including those that found nothing. Counts are split at {boundary:%Y-%m-%d}.

{md_table(corrections, {"development": ",", "test": ","})}

Exact times are in `outputs/{ctx.run_id}/corrections_detail.csv`.

## Tables written

{md_table(saved[["table", "partition", "rows", "first_available_at", "last_available_at"]], {"rows": ","})}
""",
        encoding="utf-8",
    )
    large = (differences.abs() > 0.02).sum()
    (ctx.reports / "synchronization_report.md").write_text(
        f"""# Synchronization

All statistics use the development period.

- All timestamps are UTC. Bars are labelled by opening time and available one hour later.
- Hours in which only some pairs have a price: {sync["hours_with_only_some_pairs"]}.
- XRPUSDT / BTCUSDT against XRPBTC: median difference {sync["triangle_median"]:.3%}, 99th percentile
  {sync["triangle_p99"]:.3%}, largest {sync["triangle_max"]:.2%}, above 1% in {sync["triangle_hours_over_1pct"]} hours.
  The three pairs describe the same moment.

## Binance against Bitstamp

| Quantity | Median absolute difference | Hours over 2% |
|---|---|---|
| BTC price | {differences["BTCUSDT"].abs().median():.3%} | {large["BTCUSDT"]} |
| XRP price | {differences["XRPUSDT"].abs().median():.3%} | {large["XRPUSDT"]} |
| BTC/XRP ratio | {differences["ratio"].abs().median():.3%} | {large["ratio"]} |

Binance quotes in USDT and Bitstamp in dollars, so prices differ when USDT leaves one dollar. The ratio, which
this study depends on, is almost unaffected.
""",
        encoding="utf-8",
    )
    by_rule = corrections.set_index(["rule", "series"])[["development", "test"]].sum(axis=1)
    known = {a: by_rule.get(("published late", f"{a} on-chain"), 0) for a in ("btc", "xrp")}
    zeros = by_rule.xs("zero open interest", level="rule").sum()
    copies = by_rule.xs("exact duplicate row", level="rule").sum()
    widest = gaps["relative_move_across_gap"].abs().max()
    (ctx.reports / "phase_report.md").write_text(
        f"""# Phase 03 report: data quality

## Actual observations

- {gaps["hours"].sum()} spot hours are missing in {len(gaps)} gaps, all shared by every pair.
- {len(outliers)} extreme hourly moves in development; Bitstamp confirms {outliers["confirmed"].sum()}.
- {copies:,} exact duplicate rows and {zeros} zero values were removed from open interest.
- On-chain days published later than the 24-hour minimum: {known["btc"]} for BTC and {known["xrp"]} for XRP. Their
  recorded delay is used.
- Details: `missing_data_report.md`, `outlier_report.md`, `integrity_report.md`, `synchronization_report.md`.

## Calculated metrics

- Largest change in log(BTC/XRP) across a gap: {widest:.2%}.
- Median difference between the direct and implied XRP/BTC price: {sync["triangle_median"]:.3%}.

## Assumptions

- On-chain values are usable 24 hours after their day ends, or later if the recorded delay was longer.
- Open interest is usable 10 minutes after its timestamp.
- A zero open interest is an error, because positions never vanish entirely in these markets.

## Hypotheses

None was tested. No feature, label or forecast was computed.

## Unavailable information

- True publication times of on-chain data before late February 2021.
- Why Binance stopped trading in each gap. The outage explanation is inferred from the pattern.

## Limitations and unresolved issues

- The test partition starts on {boundary:%Y-%m-%d} and is stored separately. The boundary is recorded in
  `data/metadata/partitions.json` and cannot be changed by editing the configuration.
- The loader refuses the test partition, but the raw and interim folders still contain that period.
- Open interest jumps were kept, because genuine liquidations look the same.
- Only the 1-hour base timeframe was cleaned.

## Reproduction

```bash
python run_phase.py --phase 3 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
""",
        encoding="utf-8",
    )


def top_missing(missing: pd.DataFrame) -> pd.DataFrame:
    stacked = missing.stack([0, 1], future_stack=True).dropna().sort_values(ascending=False).head(8)
    return pd.DataFrame(
        [{"series": s, "quarter": f"{y} Q{q}", "missing": v} for (s, y, q), v in stacked.items()]
    )


def main(ctx: RunContext) -> None:
    cfg = load_all(ctx.root)
    storage = cfg["data"]["storage"]
    interim, processed = ctx.root / storage["interim"], ctx.root / storage["processed"]
    boundary = fix_boundary(ctx.root, cfg)
    log = CorrectionLog()
    tables = build_tables(cfg, interim, log)
    saved = save_partitions(ctx.root, processed, tables, boundary)
    ctx.logger.info("Saved %d tables, split at %s", len(tables), boundary)

    panel = tables["market_1h"]
    development = panel[panel["open_time"] < boundary].reset_index(drop=True)
    gaps = gap_table(development, interim)
    if panel.loc[panel["open_time"] >= boundary, "XRPUSDT_close"].isna().any():
        ctx.logger.warning("The test partition has gaps; they are counted but not described")
    outliers, test_outliers = outlier_table(cfg, panel, interim)
    sync, differences = synchronization(development), cross_source(development, interim)
    corrections = log.summary(boundary)
    missing = quarterly_missing(
        tables, pd.Timestamp(cfg["data"]["sample"]["start_utc"]), pd.Timestamp(cfg["data"]["sample"]["end_utc"])
    )

    outputs = {
        "corrections_summary": corrections, "corrections_detail": log.detail(), "gaps": gaps,
        "outliers_development": outliers, "processed_tables": saved,
        "missing_by_quarter": top_missing(missing),
    }  # fmt: skip
    for name, frame in outputs.items():
        frame.to_csv(ctx.outputs / f"{name}.csv", index=False)
    saved.to_csv(ctx.root / storage["metadata"] / "processed_tables.csv", index=False)
    (ctx.outputs / "synchronization.json").write_text(json.dumps(sync, indent=2) + "\n", encoding="utf-8")
    draw_coverage(ctx, missing, boundary)
    draw_cross_source(ctx, differences)
    write_reports(ctx, boundary, corrections, gaps, outliers, test_outliers, sync, differences, saved, missing)
