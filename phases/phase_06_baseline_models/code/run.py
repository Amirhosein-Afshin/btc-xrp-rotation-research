"""Phase 06: the two simple rules, Gate 1, and proof that long training can be interrupted.

The network is trained here only on shuffled targets. That measures speed and resuming, and reveals
nothing about whether it can forecast.
"""

from __future__ import annotations

import json
import multiprocessing
import signal
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.load import load_partition
from src.evaluation.gates import evaluate_g1
from src.evaluation.metrics import performance
from src.features.engine import column_specs, full_history_columns
from src.models.inputs import InputPreparer, TrainingSet, usable_rows
from src.models.isolated import map_isolated
from src.models.rehearsal import save_training_set, time_trees, train_and_die
from src.models.tabular import build_model
from src.optimization.trials import planned_trials
from src.portfolio import benchmarks
from src.portfolio.simulator import simulate, venue_from_market
from src.portfolio.state import random_positions, state_path
from src.utils.config import label_span_bars, load_all
from src.utils.run_context import RunContext
from src.validation.splits import nested_walk_forward

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
NAMES = {"momentum_rule": "Momentum", "moving_average_rule": "Moving average"}


def md_table(frame: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    formats = formats or {}

    def cell(column: str, value: object) -> str:
        if isinstance(value, (bool, np.bool_)):
            return "yes" if value else "no"
        return format(value, formats[column]) if column in formats else str(value)

    lines = ["| " + " | ".join(str(c).replace("_", " ") for c in frame) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(c, v) for c, v in zip(frame, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def outer_folds(cfg: dict, n: int) -> list:
    settings = cfg["project"]["walk_forward"]
    return list(
        nested_walk_forward(
            n, outer_folds=settings["outer_folds"], inner_folds=settings["inner_folds"],
            min_train=settings["min_train_bars"], label_span=label_span_bars(cfg["backtest"]),
            embargo=settings["embargo_bars"], scheme=settings["primary_scheme"],
            inner_min_train_fraction=settings["inner_min_train_fraction"],
        )
    )  # fmt: skip


def rule_signals(market: pd.DataFrame, cfg: dict) -> dict[str, np.ndarray]:
    frame, lookback = market.set_index("open_time"), cfg["evaluation"]["rule_lookback_bars"]
    btc, xrp = frame["BTCUSDT_close"], frame["XRPUSDT_close"]
    coverage = cfg["feature"]["parameters"]["min_window_coverage"]
    return {
        "momentum_rule": benchmarks.momentum_signals(btc, xrp, lookback),
        "moving_average_rule": benchmarks.moving_average_signals(btc, xrp, lookback, coverage),
    }


def run_rules(market: pd.DataFrame, cfg: dict, folds: list, seed: int) -> tuple[pd.DataFrame, dict, dict]:
    """Every rule on every outer fold, with random strategies of the same activity."""
    initial, days = cfg["project"]["capital"]["initial_xrp"], cfg["project"]["research"]["annualization_days"]
    simulations = cfg["evaluation"]["random_timing"]["simulations"]
    variants = {
        "base": venue_from_market(market, cfg), "no costs": venue_from_market(market, cfg, multiplier=0),
        "direct route": venue_from_market(market, cfg, route="direct"),
    }  # fmt: skip
    rows, actual, chance = [], {}, {}
    for name, signals in rule_signals(market, cfg).items():
        rng = np.random.default_rng(seed)
        actual[name], chance[name] = 0.0, np.zeros(simulations)
        for number, (_, validation, _) in enumerate(folds, start=1):
            for variant, whole in variants.items():
                venue = whole.between(validation.start, validation.stop)
                result = simulate(venue, signals[validation.start : validation.stop], initial)
                usd = pd.Series(venue.xrp_close).dropna().iloc[-1]
                rows.append({"rule": name, "fold": number, "variant": variant} | performance(result, usd, days))
                if variant == "base":
                    entries, exits = benchmarks.btc_spells(result)
                    actual[name] += float(benchmarks.spell_growth(venue, entries, exits))
                    chance[name] += benchmarks.random_timing(venue, entries, exits, simulations, rng)
    return pd.DataFrame(rows), actual, chance


def shuffled_training_set(cfg: dict, market: pd.DataFrame, folds: list, ctx: RunContext) -> tuple[TrainingSet, dict]:
    """Inputs of the largest inner training window, with targets in random order."""
    features = load_partition("features", "development", ctx.phase, ctx.root)[list(column_specs(cfg["feature"]))]
    labels = load_partition("labels", "development", ctx.phase, ctx.root)
    target = labels[f"target_{cfg['backtest']['target']['horizon_bars']}h"]
    settings, rng = cfg["feature"]["portfolio_state"], np.random.default_rng(ctx.seed)
    venue = venue_from_market(market, cfg)
    states = np.stack(
        [state_path(venue, random_positions(venue, settings, rng), settings) for _ in range(settings["training_paths"])]
    )
    required = full_history_columns(cfg)
    late, limits = [c for c in features if c not in required], cfg["feature"]["late_history"]
    clip = cfg["model"]["inputs"]["clip"]
    unused = {}
    for number, (train, _, _) in enumerate(folds, start=1):
        rows = usable_rows(train, features, target.reset_index(drop=True), required)
        unused[f"fold {number}"] = InputPreparer(late, limits["min_training_coverage"], clip).fit(features, rows, states).unused
    window = folds[-1][2][-1][0]
    rows = usable_rows(window, features, target.reset_index(drop=True), required)
    preparer = InputPreparer(late, limits["min_training_coverage"], clip).fit(features, rows, states)
    shuffled = np.full(len(features), np.nan)
    shuffled[rows] = rng.permutation(target.to_numpy()[rows])
    data = TrainingSet(preparer.transform(features), preparer.transform_state(states), shuffled, rows, label_span_bars(cfg["backtest"]))
    return data, unused


def check_resume(ctx: RunContext, cfg: dict, data: TrainingSet, folder: Path, plan: list[dict]) -> dict:
    """Kill a real training run after its third epoch, resume it, and compare with an unbroken run."""
    training = cfg["model"]["neural_training"] | {"max_epochs": 6}
    parameters, stored, checkpoint = plan[0]["parameters"], folder / "data.npz", folder / "check.pt"
    save_training_set(stored, data)
    process = multiprocessing.get_context("spawn").Process(
        target=train_and_die, args=(stored, parameters, training, ctx.seed, checkpoint, 3)
    )
    process.start()
    process.join(300)
    if process.exitcode != -signal.SIGKILL:
        raise RuntimeError(f"The interrupted run ended with code {process.exitcode}")
    epochs: list[int] = []
    resumed = build_model("tcn", parameters, training, ctx.seed).fit(data, checkpoint, epochs.append)
    straight = build_model("tcn", parameters, training, ctx.seed).fit(data)
    rows = data.rows[-2000:]
    a, b = (m.predict(data.inputs, rows, data.states[0, rows]) for m in (resumed, straight))
    return {
        "device": str(resumed.device), "killed_after_epoch": 3, "resumed_at_epoch": epochs[0],
        "largest_forecast_difference": float(np.abs(a - b).max()), "forecast_spread": float(b.std()),
        "identical_history": resumed.history == straight.history,
    }  # fmt: skip


def estimate_time(cfg: dict, data: TrainingSet, folds: list, folder: Path, plans: dict, seed: int) -> dict:
    """Seconds of Phase 07, from short runs of the very trials it will contain."""
    small = TrainingSet(data.inputs, data.states, data.target, data.rows[:10_000], data.label_span)
    training = cfg["model"]["neural_training"] | {"max_epochs": 2}
    per_row = []
    for trial in plans["tcn"]:
        moments: list[float] = []
        build_model("tcn", trial["parameters"], training, seed).fit(small, None, lambda _: moments.append(time.perf_counter()))
        per_row.append((moments[1] - moments[0]) / len(small.rows))
    inner_rows = sum(len(train) for _, _, inner in folds for train, _ in inner)
    outer_rows = sum(len(train) for train, _, _ in folds)
    inner_bars = sum(len(v) for _, _, inner in folds for _, v in inner)
    sample = plans["lightgbm"][:8]
    timings = map_isolated(time_trees, [(folder / "data.npz", t["parameters"], seed, 1500) for t in sample], workers=4)
    fit_time, step_time = np.mean(timings, axis=0)
    trees = len(plans["lightgbm"]) * (fit_time * inner_rows / len(data.rows) + step_time * inner_bars) / 4
    epoch_all = float(np.sum(per_row)) * inner_rows + float(np.mean(per_row)) * outer_rows
    return {
        "network_seconds_per_epoch_of_everything": epoch_all,
        "network_hours_if_15_epochs": epoch_all * 15 / 3600, "network_hours_if_40_epochs": epoch_all * 40 / 3600,
        "network_fits": len(plans["tcn"]) * sum(len(i) for _, _, i in folds) + len(folds),
        "lightgbm_hours_on_4_processes": trees / 3600,
        "slowest_trial_share": float(np.max(per_row) / np.sum(per_row)),
    }  # fmt: skip


def draw(ctx: RunContext, table: pd.DataFrame, actual: dict, chance: dict) -> None:
    base = table[table["variant"] == "base"].pivot(index="fold", columns="rule", values="log_growth")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), width_ratios=[1.1, 1])
    x, width = np.arange(len(base)), 0.38
    for k, (rule, color) in enumerate(zip(NAMES, (BLUE, ORANGE))):
        left.bar(x + (k - 0.5) * width, base[rule], width * 0.94, color=color, label=NAMES[rule])
    left.axhline(0, color=INK, linewidth=1)
    left.set_xticks(x, [f"Fold {n}" for n in base.index])
    left.set_ylabel("log growth in XRP; 0 equals holding XRP", color=MUTED, fontsize=9)
    left.set_title("Growth per fold, after costs", loc="left", fontsize=12, color=INK)
    left.legend(frameon=False, fontsize=9.5)
    for y, (rule, color) in enumerate(zip(NAMES, (BLUE, ORANGE))):
        low, middle, high = np.percentile(chance[rule], [5, 50, 90])
        right.plot([low, high], [y, y], color="#c9c9c9", linewidth=8, solid_capstyle="round",
                   label="Random timing, 5th to 90th percentile" if y == 0 else None)  # fmt: skip
        right.plot(middle, y, "|", color=INK, markersize=14, label="Random timing, median" if y == 0 else None)
        right.plot(actual[rule], y, "o", color=color, markersize=11, markeredgecolor="white")
        right.annotate(NAMES[rule], (actual[rule], y), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9.5)
    right.set_yticks([])
    right.set_ylim(-0.6, 2.4)
    right.set_xlabel("log growth summed over six folds", color=MUTED, fontsize=9)
    right.set_title("Against random strategies with equal activity", loc="left", fontsize=12, color=INK)
    right.legend(frameon=False, fontsize=9, loc="upper left", ncol=1)
    for ax, axis in ((left, "y"), (right, "x")):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.grid(axis=axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ctx.figures / "simple_rules.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(ctx: RunContext, cfg: dict, table: pd.DataFrame, gate: dict, resume: dict, hours: dict, unused: dict) -> None:
    criteria = cfg["evaluation"]["gates"]["G1"]["criteria"]
    base = table[table["variant"] == "base"]
    folds = base.pivot(index="fold", columns="rule", values="log_growth").rename(columns=NAMES).reset_index()
    totals = table.groupby(["rule", "variant"], sort=False).agg(
        summed_log_growth=("log_growth", "sum"), worst_drawdown=("max_drawdown_xrp", "max"),
        trades=("rebalances", "sum"), time_in_btc=("time_in_btc", "mean"), costs_in_xrp=("total_costs", "sum"),
    ).reset_index()  # fmt: skip
    decision = pd.DataFrame(gate["table"])
    if gate["passed"]:
        meaning = "Phase 07 may start after approval."
    else:
        meaning = (
            "The runner blocks Phase 07. Neither rule uses a learned model, so this does not show that a model\n"
            "would fail. Going on is the user's decision and needs a written reason (`--override-gate`)."
        )
    hidden = "\n".join(f"| {f} | {', '.join(c) if c else 'none'} |" for f, c in unused.items())
    (ctx.reports / "phase_report.md").write_text(
        f"""# Phase 06 report: simple rules, Gate 1 and training system

**Gate 1: {"passed" if gate["passed"] else "failed"}.** {meaning}

## Actual observations

- Both rules were run on six outer validation folds after costs, with the {cfg["evaluation"]["rule_lookback_bars"]}-hour lookback fixed in advance.
- A network training run was killed after epoch {resume["killed_after_epoch"]} and resumed at epoch {resume["resumed_at_epoch"]} on `{resume["device"]}`.

## Calculated metrics

### Gate 1

Required: median growth above {criteria["median_fold_log_growth_above"]:g}, at least {criteria["min_positive_folds"]} positive folds, and at least the {criteria["min_random_timing_percentile"]}th percentile of random timing.

{md_table(decision, {"median_log_growth": "+.3f", "random_timing_percentile": ".1f"})}

### Log growth in XRP per fold

{md_table(folds, {n: "+.2f" for n in NAMES.values()})}

### All folds together

{md_table(totals, {"summed_log_growth": "+.2f", "worst_drawdown": ".0%", "time_in_btc": ".0%", "costs_in_xrp": ",.0f"})}

`No costs` shows how much of the result is due to trading costs.

### Training system

- Largest difference between the resumed and the unbroken run: {resume["largest_forecast_difference"]:.1e}, against a
  forecast spread of {resume["forecast_spread"]:.1e}. Training histories identical: {"yes" if resume["identical_history"] else "no"}.
- Estimated time of Phase 07: {hours["network_hours_if_15_epochs"]:.1f} to {hours["network_hours_if_40_epochs"]:.1f} hours for {hours["network_fits"]} network fits (15 to 40 epochs each),
  and {hours["lightgbm_hours_on_4_processes"]:.1f} hours for LightGBM on four processes.

Futures columns that are too rare in the training window of a fold, and are therefore neutral there:

| Fold | Neutral columns |
|---|---|
{hidden}

## Assumptions

- Base costs of 27 bps per rotation through USDT.
- Random strategies keep each rule's number of trades and hours in BTC within every fold.

## Hypotheses

No numbered hypothesis was tested. H1 needs the linear model, which runs in Phase 07.

## Unavailable information

- The number of epochs that real targets will need. The network has only seen shuffled targets.

## Limitations and unresolved issues

- Six folds are few. A rule can meet or miss a criterion by luck.
- Each fold starts with 10,000 XRP, so summed growth is not the result of one continuous account.
- LightGBM and PyTorch crash if they share a process on macOS. LightGBM therefore runs in separate processes.

## Reproduction

```bash
python run_phase.py --phase 6 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
""",
        encoding="utf-8",
    )


def main(ctx: RunContext) -> dict:
    cfg = load_all(ctx.root)
    market = load_partition("market_1h", "development", ctx.phase, ctx.root)
    market = market[market["open_time"] >= pd.Timestamp(cfg["data"]["sample"]["start_utc"])].reset_index(drop=True)
    folds = outer_folds(cfg, len(market))

    table, actual, chance = run_rules(market, cfg, folds, ctx.seed)
    percentile = {name: float((chance[name] < actual[name]).mean() * 100) for name in actual}
    base = table[table["variant"] == "base"]
    growth = {name: base.loc[base["rule"] == name, "log_growth"].tolist() for name in actual}
    gate = evaluate_g1(growth, percentile, cfg["evaluation"]["gates"]["G1"]["criteria"])
    ctx.logger.info("Gate 1 %s. %s", "passed" if gate["passed"] else "failed", gate["evidence"])

    plans = {m: planned_trials(cfg["optimization"], m, ctx.seed) for m in cfg["optimization"]["search"]["trials"]}
    folder = ctx.outputs / "training_check"
    folder.mkdir()
    data, unused = shuffled_training_set(cfg, market, folds, ctx)
    resume = check_resume(ctx, cfg, data, folder, plans["tcn"])
    ctx.logger.info("Resume check: %s", resume)
    if resume["resumed_at_epoch"] != 4 or resume["largest_forecast_difference"] > 0.01 * resume["forecast_spread"]:
        raise RuntimeError("A resumed run does not match an unbroken one")
    hours = estimate_time(cfg, data, folds, folder, plans, ctx.seed)
    ctx.logger.info("Time estimate: %s", hours)
    for path in folder.iterdir():  # large and reproducible
        path.unlink()
    folder.rmdir()

    table.to_csv(ctx.outputs / "rules_by_fold.csv", index=False)
    pd.DataFrame(chance).to_csv(ctx.outputs / "random_timing.csv", index=False)
    content = {"gate": gate, "summed_growth": actual, "resume_check": resume, "time_estimate": hours, "neutral_columns": unused}
    (ctx.outputs / "results.json").write_text(json.dumps(content, indent=2, default=str) + "\n", encoding="utf-8")
    (ctx.outputs / "planned_trials.json").write_text(json.dumps(plans, indent=1) + "\n", encoding="utf-8")
    draw(ctx, table, actual, chance)
    write_report(ctx, cfg, table, gate, resume, hours, unused)
    return {"gate": gate}
