"""Phase 05: labels, folds and the portfolio engine, exercised on development data.

Holding benchmarks are evaluated here because they involve no choice. The momentum and
moving-average rules are implemented and tested, but their results belong to Gate 1 in Phase 06.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from decimal import Decimal

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.data.load import PROCESSED, load_partition
from src.evaluation.metrics import performance
from src.features.engine import full_history_columns
from src.portfolio import benchmarks
from src.portfolio.ledger import replay
from src.portfolio.state import random_positions, state_path
from src.portfolio.simulator import simulate, simulate_balanced, venue_from_market
from src.targets.labels import relative_forward_return
from src.utils.config import label_span_bars, load_all, one_way_rotation_cost_bps
from src.utils.run_context import RunContext
from src.validation.splits import nested_walk_forward

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, PALE = "#257de0", "#f47230", "#bcd7f8"


def style(ax: plt.Axes, title: str) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, color=INK)


def save(ctx: RunContext, fig: plt.Figure, name: str) -> None:
    fig.savefig(ctx.figures / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def md_table(frame: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    formats = formats or {}

    def cell(column: str, value: object) -> str:
        if isinstance(value, pd.Timestamp):
            return value.strftime("%Y-%m-%d")
        return format(value, formats[column]) if column in formats else str(value)

    lines = ["| " + " | ".join(c.replace("_", " ") for c in frame) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(c, v) for c, v in zip(frame, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def build_labels(market: pd.DataFrame, backtest: dict) -> pd.DataFrame:
    frame, delay = market.set_index("open_time"), backtest["execution"]["signal_delay_bars"]
    labels = pd.DataFrame(index=frame.index)
    for horizon in backtest["target"]["candidate_horizons"]:
        labels[f"target_{horizon}h"] = relative_forward_return(
            frame["BTCUSDT_open"], frame["XRPUSDT_open"], horizon, delay
        )
    return labels


def build_folds(cfg: dict, index: pd.DatetimeIndex, usable: pd.Series, scheme: str) -> list[dict]:
    """Dates and row counts of every outer and inner fold for the main horizon."""
    settings, span = cfg["project"]["walk_forward"], label_span_bars(cfg["backtest"])
    nested = nested_walk_forward(
        len(index), outer_folds=settings["outer_folds"], inner_folds=settings["inner_folds"],
        min_train=settings["min_train_bars"], label_span=span, embargo=settings["embargo_bars"],
        scheme=scheme, inner_min_train_fraction=settings["inner_min_train_fraction"],
    )  # fmt: skip
    rows = []
    for number, (train, validation, inner) in enumerate(nested, start=1):
        for level, (a, b) in enumerate([(train, validation), *inner]):
            rows.append(
                {
                    "scheme": scheme, "outer": number, "inner": level,
                    "train_first": a.start, "train_stop": a.stop, "validation_first": b.start, "validation_stop": b.stop,
                    "train_start": index[a.start], "train_end": index[a.stop - 1],
                    "validation_start": index[b.start], "validation_end": index[b.stop - 1],
                    "train_rows": int(usable.iloc[a.start : a.stop].sum()),
                    "validation_rows": int(usable.iloc[b.start : b.stop].sum()),
                    "purged_and_embargoed": b.start - a.stop,
                }
            )  # fmt: skip
    return rows


def break_even(labels: pd.DataFrame, costs: dict[str, float]) -> pd.DataFrame:
    """Hit rate at which switching pays, if moves are equally large when right and when wrong."""
    rows = []
    for column in labels:
        size = labels[column].abs().dropna()
        daily = size.groupby(size.index.floor("1D")).mean().sort_values(ascending=False)
        for route, cost in costs.items():
            rows.append(
                {
                    "target": column, "route": route, "cost_bps": cost, "average_move": size.mean(),
                    "median_move": size.median(), "moves_above_cost": (size > cost / 1e4).mean(),
                    "hit_rate_needed": 0.5 + cost / 1e4 / (2 * size.mean()),
                    "share_of_movement_in_top_5pct_days": daily.head(int(len(daily) * 0.05)).sum() / daily.sum(),
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def accounting_drill(market: pd.DataFrame, cfg: dict, seed: int, initial: float) -> pd.DataFrame:
    """Hundreds of random switches at real prices. Only the bookkeeping is of interest."""
    rows = []
    for route in cfg["backtest"]["execution"]["routes"]:
        venue = venue_from_market(market, cfg, route)
        signals = np.random.default_rng(seed).choice(["BUY", "SELL", "NEUTRAL"], len(market), p=[0.01, 0.01, 0.98])
        result = simulate(venue, signals, initial)
        rebuilt = replay(result.ledger, {"xrp": Decimal(str(initial))})
        exact = max(abs(float(rebuilt[a] - getattr(result.final, a))) for a in rebuilt)
        formula = float(benchmarks.spell_growth(venue, *benchmarks.btc_spells(result)))
        growth = float(np.log(float(result.final.xrp) / initial))
        rows.append(
            {
                "route": route, "trades": len(result.trades), "orders": len(result.ledger),
                "largest_replay_difference": exact, "log_growth_difference_from_formula": abs(growth - formula),
                "average_cost_bps": (result.trades["cost_xrp"] / result.trades["wealth_before_xrp"]).mean() * 1e4,
            }
        )  # fmt: skip
        result.ledger.head(200).to_csv(cfg["_outputs"] / f"sample_ledger_{route}.csv", index=False)
    return pd.DataFrame(rows)


def state_check(market: pd.DataFrame, cfg: dict, seed: int, initial: float) -> tuple[pd.DataFrame, float]:
    """Portfolio-state inputs on random paths, and their wealth against the exact engine."""
    settings, rng = cfg["feature"]["portfolio_state"], np.random.default_rng(seed)
    venue = replace(venue_from_market(market, cfg), filters=None)
    positions = [random_positions(venue, settings, rng) for _ in range(settings["training_paths"])]
    states = [state_path(venue, p, settings) for p in positions]
    signals = np.where(np.roll(positions[0], -venue.delay), "BUY", "SELL")
    wealth = np.log(simulate(venue, signals, initial).equity.iloc[: -settings["drawdown_window_bars"]])
    drawdown = wealth - wealth.rolling(settings["drawdown_window_bars"], min_periods=1).max()
    difference = (states[0]["wealth_drawdown"].reindex(drawdown.index) - drawdown).abs().max()
    summary = pd.concat(states).quantile([0.01, 0.25, 0.5, 0.75, 0.99]).T.rename_axis("input").reset_index()
    summary.columns = ["input", "p01", "p25", "median", "p75", "p99"]
    return summary, float(difference)


def holding_benchmarks(market: pd.DataFrame, cfg: dict, folds: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    initial, days = cfg["project"]["capital"]["initial_xrp"], cfg["project"]["research"]["annualization_days"]
    outer = folds[(folds["scheme"] == "expanding") & (folds["inner"] == 0)]
    periods = {f"fold {r.outer}": (r.validation_first, r.validation_stop) for r in outer.itertuples()}
    periods["all folds"] = (int(outer["validation_first"].min()), int(outer["validation_stop"].max()))
    whole = venue_from_market(market, cfg)
    rows, curves = [], {}
    for period, (start, stop) in periods.items():
        venue = whole.between(start, stop)
        n = stop - start
        results = {
            "hold_xrp": simulate(venue, benchmarks.hold_xrp_signals(n), initial),
            "hold_btc": simulate(venue, benchmarks.hold_btc_signals(n), initial),
            "fixed_50_50": simulate_balanced(venue, initial),
        }
        usd = pd.Series(venue.xrp_close).dropna().iloc[-1]
        for name, result in results.items():
            rows.append({"period": period, "benchmark": name} | performance(result, usd, days))
        if period == "all folds":
            curves = {name: r.equity for name, r in results.items()}
    return pd.DataFrame(rows), curves


def route_evidence(market: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    traded = market[market["tradable"]]
    size = cfg["project"]["capital"]["initial_xrp"]
    tick = cfg["backtest"]["exchange_filters"]["XRPBTC"]["tick_size"]
    frame = pd.DataFrame(
        {
            "year": traded["open_time"].dt.year,
            "order_share_of_xrpbtc_hour": size / traded["XRPBTC_volume"],
            "order_share_of_xrpusdt_hour": size / traded["XRPUSDT_volume"],
            "xrpbtc_tick_bps": tick / traded["XRPBTC_close"] * 1e4,
        }
    )
    return frame.groupby("year").median().reset_index()


def draw_folds(ctx: RunContext, folds: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    outer = folds[(folds["scheme"] == "expanding") & (folds["inner"] == 0)]
    for y, row in enumerate(outer.itertuples()):
        for start, end, color in (
            (row.train_start, row.train_end, PALE), (row.validation_start, row.validation_end, BLUE)
        ):  # fmt: skip
            left, right = mdates.date2num(start), mdates.date2num(end)
            ax.barh(y, right - left, left=left, height=0.55, color=color)
    ax.set_yticks(range(len(outer)), [f"Fold {n}" for n in outer["outer"]])
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(handles=[Patch(color=PALE, label="Training"), Patch(color=BLUE, label="Validation")],
              frameon=False, fontsize=9.5, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0))  # fmt: skip
    style(ax, "Outer folds, all before the test period")
    save(ctx, fig, "outer_folds")


def draw_moves(ctx: RunContext, labels: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    yearly = labels.abs().groupby(labels.index.year).mean() * 100
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x, width = np.arange(len(yearly)), 0.38
    for k, (column, color) in enumerate(zip(yearly, (ORANGE, BLUE))):
        hours = column.removeprefix("target_").removesuffix("h")
        ax.bar(x + (k - 0.5) * width, yearly[column], width * 0.94, color=color, label=f"{hours} hours")
    ax.axhline(cost_bps / 100, color=INK, linewidth=1.2, label=f"Cost of one switch, {cost_bps / 100:.2f}%")
    ax.set_xticks(x, yearly.index)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_ylabel("% average absolute move", color=MUTED, fontsize=9)
    ax.set_ylim(0, yearly.to_numpy().max() * 1.22)
    ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper right")
    style(ax, "Average BTC-minus-XRP move by horizon, development period")
    save(ctx, fig, "move_size_by_year")
    return yearly


def draw_benchmarks(ctx: RunContext, curves: dict[str, pd.Series]) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    names = {"hold_btc": ("Hold BTC", BLUE), "fixed_50_50": ("50/50", ORANGE), "hold_xrp": ("Hold XRP", INK)}
    for name, (label, color) in names.items():
        daily = curves[name].resample("1D").last()
        ax.plot(daily.index, daily, color=color, linewidth=1.8, label=label)
    ax.set_yscale("log")
    ticks = [2500, 5000, 10000, 20000, 40000]
    ax.set_yticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_ylabel("XRP, log scale", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    style(ax, "Wealth in XRP from 10,000 XRP across the six validation blocks, after costs")
    save(ctx, fig, "holding_benchmarks")


def write_reports(ctx: RunContext, cfg: dict, facts: dict, tables: dict[str, pd.DataFrame]) -> None:
    folds, breaks, bench = tables["folds"], tables["break_even"], tables["benchmarks"]
    outer = folds[(folds["scheme"] == "expanding") & (folds["inner"] == 0)]
    (ctx.reports / "folds_report.md").write_text(
        f"""# Folds

{facts["span"]} rows are purged because their label reaches into validation, and {facts["embargo"]} more are left out as an embargo.

## Outer folds, expanding

{md_table(outer[["outer", "train_start", "train_end", "validation_start", "validation_end", "train_rows", "validation_rows"]], {"train_rows": ",", "validation_rows": ","})}

Row counts include only hours with a complete label and every column whose source covers the sample. The three inner folds of each
outer fold, and the rolling variant, are in `outputs/{ctx.run_id}/folds.csv`.
""",
        encoding="utf-8",
    )
    percent = {"average_move": ".2%", "median_move": ".2%", "moves_above_cost": ".0%", "hit_rate_needed": ".1%",
               "share_of_movement_in_top_5pct_days": ".0%", "cost_bps": ".1f"}  # fmt: skip
    yearly = tables["yearly"].rename_axis("year").reset_index()
    (ctx.reports / "target_report.md").write_text(
        f"""# Target

{md_table(breaks, percent)}

`hit rate needed` assumes that moves are equally large when the forecast is right and wrong, and that each
forecast leads to a switch. A position held through several forecasts pays the cost only once.

## Average absolute move by year, percent

{md_table(yearly, {c: ".2f" for c in tables["yearly"]})}
""",
        encoding="utf-8",
    )
    share = {"order_share_of_xrpbtc_hour": ".2%", "order_share_of_xrpusdt_hour": ".2%", "xrpbtc_tick_bps": ".1f"}
    (ctx.reports / "route_decision.md").write_text(
        f"""# Trading route

**Decision: rotate through USDT.** The direct XRPBTC market is reported as a sensitivity.

The direct route looks cheaper on paper ({facts["direct_bps"]:g} against {facts["usdt_bps"]:g} bps), but the medians below show its market
becoming thin relative to a 10,000 XRP order, and one price tick reaching sizes above the assumed spread of
7 bps. Costs could therefore be higher than assumed exactly where they matter most.

{md_table(tables["route"], share)}

The choice was made before any model was fitted. A strategy that is profitable only on the direct route
does not count as profitable.
""",
        encoding="utf-8",
    )
    shown = bench[bench["benchmark"] != "hold_xrp"]
    pivot = shown.pivot(index="period", columns="benchmark", values="log_growth").reset_index()
    total = bench[bench["period"] == "all folds"]
    columns = ["benchmark", "final_xrp", "xrp_return", "max_drawdown_xrp", "rebalances", "total_costs"]
    drill = tables["drill"]
    main = breaks[(breaks["target"] == "target_24h") & (breaks["route"] == "via_usdt")].iloc[0]
    short = breaks[(breaks["target"] == "target_8h") & (breaks["route"] == "via_usdt")].iloc[0]
    (ctx.reports / "phase_report.md").write_text(
        f"""# Phase 05 report: target, folds and portfolio engine

## Actual observations

- Labels exist for {facts["labelled"]:,} of {facts["rows"]:,} development hours at the 24-hour horizon.
- {facts["usable"]:,} hours have both a label and every column whose source covers the whole sample.
- Six outer folds were fixed; validation runs from {outer["validation_start"].min():%Y-%m-%d} to {outer["validation_end"].max():%Y-%m-%d}.

## Calculated metrics

### What a forecast must achieve, through USDT

| Horizon | Average move | Hit rate needed |
|---|---|---|
| 8 hours | {short["average_move"]:.2%} | {short["hit_rate_needed"]:.1%} |
| 24 hours | {main["average_move"]:.2%} | {main["hit_rate_needed"]:.1%} |

The most volatile 5% of days contain {main["share_of_movement_in_top_5pct_days"]:.0%} of all 24-hour movement.

### Holding benchmarks over the six validation blocks, after costs

{md_table(total[columns], {"final_xrp": ",.0f", "xrp_return": "+.1%", "max_drawdown_xrp": ".1%", "total_costs": ",.0f"})}

Log growth in XRP per fold, where zero equals holding XRP:

{md_table(pivot, {"hold_btc": "+.2f", "fixed_50_50": "+.2f"})}

### Bookkeeping check with random switches at real prices

{md_table(drill, {"largest_replay_difference": ".1e", "log_growth_difference_from_formula": ".1e", "average_cost_bps": ".1f"})}

The formula ignores lot rounding, which explains its difference.

### Portfolio-state inputs on random training paths

{md_table(tables["portfolio_state"], {c: "+.2f" for c in ("p01", "p25", "median", "p75", "p99")})}

Their wealth differs from the exact engine by at most {facts["state_difference"]:.0e} in log terms.

## Assumptions

- {facts["usdt_bps"]:g} bps per rotation through USDT, including a fee of 10 bps per order. The fee tier was not confirmed.
- Orders fill completely at the hour's opening price plus spread and slippage.
- Current lot sizes apply to all history.

## Hypotheses

None was tested. The momentum and moving-average rules are implemented, but their results belong to Gate 1.

## Unavailable information

- Historical order books, so slippage in violent hours cannot be measured.
- Historical fee tiers and lot sizes.

## Limitations and unresolved issues

- Neighbouring labels overlap. The validation blocks hold only about {facts["independent"]:,} independent 24-hour windows.
- Each fold starts and ends in XRP, which adds one conversion for strategies that finish in BTC.
- Models learn portfolio state from random position paths. A trained strategy may visit other states more often.
- The route decision is explained in `route_decision.md`; fold dates are in `folds_report.md`.

## Reproduction

```bash
python run_phase.py --phase 5 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
""",
        encoding="utf-8",
    )


def main(ctx: RunContext) -> None:
    cfg = load_all(ctx.root)
    cfg["_outputs"] = ctx.outputs
    backtest = cfg["backtest"]
    market = load_partition("market_1h", "development", ctx.phase, ctx.root)
    features = load_partition("features", "development", ctx.phase, ctx.root).set_index("open_time")
    market = market[market["open_time"] >= features.index[0]].reset_index(drop=True)
    if not (market["open_time"] == features.index).all():
        raise RuntimeError("Market and feature tables are not aligned")

    labels = build_labels(market, backtest)
    path = ctx.root / PROCESSED / "development" / "labels.parquet"
    labels.reset_index().to_parquet(path, index=False)
    main_target = f"target_{backtest['target']['horizon_bars']}h"
    usable = features[full_history_columns(cfg)].notna().all(axis=1) & labels[main_target].notna()

    schemes = [cfg["project"]["walk_forward"][k] for k in ("primary_scheme", "robustness_scheme")]
    folds = pd.DataFrame([row for s in schemes for row in build_folds(cfg, labels.index, usable, s)])
    costs = {route: one_way_rotation_cost_bps(backtest, route) for route in backtest["execution"]["routes"]}
    initial = cfg["project"]["capital"]["initial_xrp"]
    bench, curves = holding_benchmarks(market, cfg, folds)
    ctx.logger.info("Built labels, %d folds and holding benchmarks", len(folds))

    states, state_difference = state_check(market, cfg, ctx.seed, initial)
    if state_difference > 1e-9:
        raise RuntimeError("Portfolio state disagrees with the portfolio engine")
    tables = {
        "folds": folds,
        "portfolio_state": states,
        "break_even": break_even(labels, costs),
        "benchmarks": bench,
        "drill": accounting_drill(market, cfg, ctx.seed, initial),
        "route": route_evidence(market, cfg),
        "yearly": draw_moves(ctx, labels, costs["via_usdt"]),
    }
    if tables["drill"]["largest_replay_difference"].max() > 1e-9:
        raise RuntimeError("The ledger does not reproduce the balances")
    outer = folds[(folds["scheme"] == "expanding") & (folds["inner"] == 0)]
    hours = int((outer["validation_stop"] - outer["validation_first"]).sum())
    facts = {
        "rows": len(labels), "labelled": int(labels[main_target].notna().sum()), "usable": int(usable.sum()),
        "span": label_span_bars(backtest), "embargo": cfg["project"]["walk_forward"]["embargo_bars"],
        "state_difference": state_difference,
        "independent": hours // backtest["target"]["horizon_bars"],
        "usdt_bps": costs["via_usdt"], "direct_bps": costs["direct"],
        "labels_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }  # fmt: skip
    for name, table in tables.items():
        table.to_csv(ctx.outputs / f"{name}.csv", index=name == "yearly")
    (ctx.outputs / "facts.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    draw_folds(ctx, folds)
    draw_benchmarks(ctx, curves)
    write_reports(ctx, cfg, facts, tables)
