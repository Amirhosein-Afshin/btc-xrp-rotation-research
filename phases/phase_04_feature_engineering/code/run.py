"""Phase 04: compute the features on development data and describe them.

No label or future return is computed here, so no choice in this phase can have been made by
looking at what a feature predicts.
"""

from __future__ import annotations

import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.data.load import PROCESSED, load_partition
from src.features import diagnostics
from src.features.engine import EVENT_TABLES, bars_from_market, column_specs, compute_features, full_history_columns
from src.utils.config import load_all
from src.utils.run_context import RunContext

INK, MUTED = "#191919", "#666666"
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#2370cd", "#84b9f3", "#efefef", "#f3a3a3", "#dc3c3d"])
NOTABLE_CORRELATION = 0.7


def heatmap(ctx: RunContext, table: pd.DataFrame, limit: float, title: str, label: str, name: str) -> None:
    values = table.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(0.55 * len(table.columns) + 4.5, 0.38 * len(table) + 2))
    image = ax.pcolormesh(np.ma.masked_invalid(values), cmap=DIVERGING, vmin=-limit, vmax=limit,
                          edgecolors="white", linewidth=1.5)  # fmt: skip
    for (row, column), value in np.ndenumerate(values):
        if np.isfinite(value) and abs(value) >= 0.3 * limit:
            ax.text(column + 0.5, row + 0.5, f"{value:.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(value) > 0.8 * limit else INK)  # fmt: skip
    ax.set_xticks(np.arange(len(table.columns)) + 0.5, table.columns, rotation=0 if len(str(table.columns[0])) < 6 else 90)
    ax.set_yticks(np.arange(len(table)) + 0.5, table.index)
    ax.invert_yaxis()
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, ax=ax, pad=0.02, extend="neither" if limit == 1 else "both")
    bar.set_label(label, color=MUTED, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0, labelsize=8.5)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    fig.savefig(ctx.figures / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def summarize(features: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    rows = []
    for column in features:
        series = features[column]
        available = series.loc[series.first_valid_index() :]
        middle = series.quantile([0.01, 0.5, 0.99])
        spread = series.quantile(0.75) - series.quantile(0.25)
        rows.append(
            {
                "column": column, "group": groups[column], "first_value": series.first_valid_index(),
                "missing_since_first": available.isna().mean(), "p01": middle[0.01], "median": middle[0.5],
                "p99": middle[0.99],
                "extreme_share": ((series - middle[0.5]).abs() > 10 * spread).mean(),
                "autocorrelation_24h": series.corr(series.shift(24)),
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def md_table(frame: pd.DataFrame, formats: dict[str, str]) -> str:
    def cell(column: str, value: object) -> str:
        if isinstance(value, pd.Timestamp):
            return value.strftime("%Y-%m-%d")
        return format(value, formats[column]) if column in formats else str(value)

    lines = ["| " + " | ".join(c.replace("_", " ") for c in frame) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(c, v) for c, v in zip(frame, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def main(ctx: RunContext) -> None:
    cfg = load_all(ctx.root)
    tables = {n: load_partition(n, "development", ctx.phase, ctx.root) for n in ["market_1h", *EVENT_TABLES]}
    bars = bars_from_market(tables.pop("market_1h"))
    features = compute_features(bars, tables, cfg)
    features = features.loc[pd.Timestamp(cfg["data"]["sample"]["start_utc"]) :]
    groups = {column: spec["group"] for column, spec in column_specs(cfg["feature"]).items()}
    early = full_history_columns(cfg)
    late = [c for c in groups if c not in early]
    if list(features) != list(groups):
        raise RuntimeError(f"Unexpected columns: {list(features)}")

    table = features.reset_index(names="open_time")
    table.insert(1, "available_at", table["open_time"] + pd.Timedelta(hours=1))
    path = ctx.root / PROCESSED / "development" / "features.parquet"
    table.to_parquet(path, index=False)
    ctx.logger.info("Saved %d rows and %d feature columns", len(table), len(features.columns))

    summary = summarize(features, groups)
    complete_core = features[early].dropna()
    complete_all = features.dropna()
    correlation = complete_core.corr("spearman")
    correlation_all = complete_all.corr("spearman")
    limit = cfg["feature"]["policy"]["redundancy_abs_correlation"]
    pairs = diagnostics.redundant_pairs(correlation_all, NOTABLE_CORRELATION)
    core_pairs = diagnostics.redundant_pairs(correlation, NOTABLE_CORRELATION)
    dimensions = diagnostics.effective_dimensions(correlation)
    inflation = diagnostics.variance_inflation(complete_core.corr()).sort_values(ascending=False)
    shift = diagnostics.yearly_shift(features)

    facts = {
        "rows": len(features), "core_complete_rows": len(complete_core),
        "core_complete_share": len(complete_core) / len(features),
        "all_blocks_complete_rows": len(complete_all),
        "all_blocks_from": str(complete_all.index.min()),
        "effective_dimensions_core": dimensions,
        "pairs_over_limit": int((core_pairs["correlation"].abs() >= limit).sum()),
        "features_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }  # fmt: skip
    (ctx.outputs / "feature_facts.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    summary.to_csv(ctx.outputs / "feature_summary.csv", index=False)
    correlation.to_csv(ctx.outputs / "correlation_core.csv")
    correlation_all.to_csv(ctx.outputs / "correlation_all_blocks.csv")
    pairs.to_csv(ctx.outputs / "correlated_pairs.csv", index=False)
    inflation.rename("variance_inflation").to_csv(ctx.outputs / "variance_inflation.csv")
    shift.to_csv(ctx.outputs / "yearly_shift.csv")
    heatmap(ctx, correlation_all, 1, f"Rank correlation between features, from {complete_all.index.min():%Y-%m}",
            "Spearman correlation", "feature_correlation")  # fmt: skip
    heatmap(ctx, shift.T, 2, "How far each feature's yearly median moves from its overall median",
            "interquartile ranges", "feature_yearly_shift")  # fmt: skip

    unstable = shift.abs().max().sort_values(ascending=False)
    (ctx.reports / "redundancy_report.md").write_text(
        f"""# Feature redundancy

Correlations of the columns with full history use {len(complete_core):,} complete hours. Nothing was dropped automatically.

- Pairs above {limit:g}, the limit for review: {facts["pairs_over_limit"]}.
- These {len(early)} columns carry about as much variety as {dimensions:.1f} independent ones.

## Pairs above {NOTABLE_CORRELATION:g}

{md_table(core_pairs, {"correlation": "+.2f"}) if len(core_pairs) else "None."}

## Pairs above {NOTABLE_CORRELATION:g} including derivatives, from {complete_all.index.min():%Y-%m}

{md_table(pairs, {"correlation": "+.2f"}) if len(pairs) else "None."}

## Variance inflation

{md_table(inflation.rename("variance_inflation").rename_axis("column").reset_index(), {"variance_inflation": ".1f"})}

Values above about 10 make single coefficients of a linear model unreliable. Ridge regression tolerates this,
but its coefficients should then not be interpreted one by one.
""",
        encoding="utf-8",
    )
    formats = {"missing_since_first": ".2%", "extreme_share": ".2%", "autocorrelation_24h": "+.2f",
               "p01": "+.3g", "median": "+.3g", "p99": "+.3g"}  # fmt: skip
    (ctx.reports / "feature_summary.md").write_text(
        "# Feature summary\n\n`extreme share` is the share of hours more than 10 interquartile ranges from the median.\n\n"
        + md_table(summary, formats) + "\n",
        encoding="utf-8",
    )  # fmt: skip
    counts = pd.Series(groups).value_counts(sort=False)
    group_table = "\n".join(f"| {g.replace('_', ' ')} | {n} |" for g, n in counts.items())
    worst = summary.loc[summary["missing_since_first"].idxmax()]
    (ctx.reports / "phase_report.md").write_text(
        f"""# Phase 04 report: features

## Actual observations

- {len(groups)} columns in six groups were computed for {len(features):,} development hours. The seventh group,
  portfolio state, depends on our own trades and is computed by the portfolio engine (Phase 05).
- The {len(early)} columns with full history are all present in {facts["core_complete_share"]:.1%} of hours.
- All {len(groups)} columns, including the {len(late)} from futures markets, are present in {len(complete_all):,} hours, from {complete_all.index.min():%Y-%m-%d}.
- Most often missing after its first value: `{worst["column"]}`, {worst["missing_since_first"]:.2%} of hours.

| Group | Columns |
|---|---|
{group_table}

## Calculated metrics

- Pairs with rank correlation above {limit:g}: {facts["pairs_over_limit"]}; above {NOTABLE_CORRELATION:g}: {len(core_pairs)}.
- Effective number of independent columns: {dimensions:.1f} of {len(early)}.
- Largest yearly shift of a median: `{unstable.index[0]}`, {unstable.iloc[0]:.1f} interquartile ranges.
- Tables: `feature_summary.md` and `redundancy_report.md`.

## Assumptions

- A window counts as full with 90% of its hours. A stricter rule would discard 6.7% of hours for weekly windows.
- A futures column that is missing is not an error. Models receive a neutral value and a flag.
- Active addresses are smoothed with a 7-day trailing median, chosen from the size of their jumps alone.

## Hypotheses

None was tested. No label or future return was computed, so nothing here says whether a feature predicts.

## Unavailable information

- Bid-ask spread and book depth features (36, 37) have no history for the sample.
- BTC exchange flows (44) were excluded in Phase 02.

## Limitations and unresolved issues

- Features are not scaled. Scaling is fitted inside each training fold later.
- Test-period features do not exist yet. Phase 09 computes them with this same code.
- Shifting medians mean that some features behave differently from year to year.

## Reproduction

```bash
python run_phase.py --phase 4 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
""",
        encoding="utf-8",
    )
