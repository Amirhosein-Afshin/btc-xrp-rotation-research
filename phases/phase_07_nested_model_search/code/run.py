"""Phase 07: the neural network and its comparison models, chosen and judged by nested walk-forward.

Every finished step is stored in `checkpoints/`, outside the run folders. If this phase is
interrupted, starting it again continues from there.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from src.data.load import PROCESSED
from src.evaluation.bootstrap import block_interval
from src.evaluation.metrics import performance
from src.models.checkpoint import TrialStore, atomic_write
from src.models.isolated import isolated_pool
from src.optimization.nested import Study, load_study, prepare, run_outer, run_trial
from src.optimization.selection import choose, score
from src.optimization.trials import planned_trials
from src.portfolio import benchmarks
from src.portfolio.simulator import simulate, simulate_balanced
from src.utils.config import label_span_bars, load_all
from src.utils.run_context import RunContext, sha256_files
from src.validation.splits import nested_walk_forward

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"tcn": "#257de0", "lightgbm": "#f47230", "linear": "#1ea672", "average": "#8a5cd6"}
LABELS = {"tcn": "Neural network (TCN)", "lightgbm": "LightGBM", "linear": "Linear", "average": "Average"}
WORKERS = 4


def md_table(frame: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    formats = formats or {}

    def cell(column: str, value: object) -> str:
        if isinstance(value, (bool, np.bool_)):
            return "yes" if value else "no"
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "-"
        return format(value, formats[column]) if column in formats else str(value)

    lines = ["| " + " | ".join(str(c).replace("_", " ") for c in frame) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(c, v) for c, v in zip(frame, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


class Search:
    """Runs trials through the store, so that nothing finished is ever repeated."""

    def __init__(self, ctx: RunContext, cfg: dict) -> None:
        self.ctx, self.cfg = ctx, cfg
        self.home = ctx.phase_dir / "checkpoints"
        self.home.mkdir(exist_ok=True)
        self.store = TrialStore(self.home / "trials")
        self.states = self.home / "training_states.npy"
        self.horizon = cfg["backtest"]["target"]["horizon_bars"]
        folder = ctx.root / PROCESSED / "development"
        sources = [folder / f"{n}.parquet" for n in ("features", "labels", "market_1h")]
        settings = [ctx.root / "configs" / f"{n}_config.yaml" for n in ("feature", "backtest", "optimization", "model")]
        folders = ("features", "models", "optimization", "portfolio", "targets", "validation")
        code = sorted(p for f in folders for p in (ctx.root / "src" / f).glob("*.py"))
        # A change in data, settings or model code starts a new search instead of mixing results.
        self.version = sha256_files(sources + settings + code)[:16]
        self.done, self.total, self.started = 0, 0, time.monotonic()

    def key(self, kind: str, trial: dict, train: range, window: range, horizon: int) -> dict:
        return {
            "kind": kind, "version": self.version, "model": trial["model"], "trial": trial["trial"],
            "parameters": trial["parameters"], "strategy": trial["strategy"], "horizon": horizon,
            "train": [train.start, train.stop], "window": [window.start, window.stop], "seed": self.ctx.seed,
        }  # fmt: skip

    def arguments(self, trial: dict, train: range, window: range, horizon: int) -> tuple:
        return self.ctx.root, self.states, trial, train, window, horizon, self.ctx.seed

    def tabular(self, jobs: list[tuple[dict, range, range]]) -> None:
        """Linear and LightGBM trials, in processes without PyTorch."""
        waiting = [(j, self.key("inner", *j, self.horizon)) for j in jobs]
        waiting = [(j, k) for j, k in waiting if self.store.get(k) is None]
        with isolated_pool(WORKERS) as pool:
            futures = {pool.submit(run_trial, *self.arguments(*j, self.horizon)): k for j, k in waiting}
            for future in as_completed(futures):
                self.store.run(futures[future], future.result)
                self.report("comparison models")

    def network(self, jobs: list[tuple[dict, range, range]]) -> None:
        for trial, train, window in jobs:
            key = self.key("inner", trial, train, window, self.horizon)
            if self.store.get(key) is not None:
                continue
            checkpoint = self.home / "networks" / f"{self.store.path(key).stem}.pt"
            self.store.run(key, lambda: run_trial(*self.arguments(trial, train, window, self.horizon), checkpoint))
            checkpoint.unlink(missing_ok=True)
            self.report("neural network", len(train) / 1e6)

    def outer(self, kind: str, trial: dict, train: range, window: range, horizon: int, average_with: Path | None = None) -> dict:
        key = self.key(kind, trial, train, window, horizon)
        if (done := self.store.get(key)) is not None:
            return done
        arguments = self.arguments(trial, train, window, horizon)
        if trial["model"] == "tcn":
            checkpoint = self.home / "networks" / f"{self.store.path(key).stem}.pt"
            arrays = self.network_arrays(trial, train, window)
            return self.store.run(key, lambda: run_outer(*arguments, checkpoint, arrays if horizon == self.horizon else None))
        with isolated_pool(1) as pool:
            future = pool.submit(run_outer, *arguments, None, None, average_with)
            return self.store.run(key, future.result)

    def network_arrays(self, trial: dict, train: range, window: range) -> Path:
        return self.home / "networks" / f"{self.store.path(self.key('outer', trial, train, window, self.horizon)).stem}.npz"

    def report(self, what: str, _: float = 0) -> None:
        self.done += 1
        minutes = (time.monotonic() - self.started) / 60
        progress = {"step": what, "finished": self.done, "of": self.total, "minutes": round(minutes, 1)}
        atomic_write(self.home / "progress.json", lambda handle: handle.write(json.dumps(progress).encode()))
        if self.done % 20 == 0:
            self.ctx.logger.info("%s: %d of %d steps, %.0f minutes", what, self.done, self.total, minutes)


def stay_awake(ctx: RunContext) -> None:
    """Prevent idle sleep on macOS until this process ends. A closed lid still sleeps."""
    if sys.platform != "darwin" or not shutil.which("caffeinate"):
        return
    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, check=False).stdout
    if "Battery Power" in power:
        ctx.logger.warning("The computer is running on battery")


def search_all(search: Search, folds: list, plans: dict) -> pd.DataFrame:
    """Score every trial on the inner folds of every outer fold."""
    jobs = {
        name: [(t, a, b) for t in plan for _, _, inner in folds for a, b in inner] for name, plan in plans.items()
    }
    waiting = {n: sum(search.store.get(search.key("inner", *j, search.horizon)) is None for j in js) for n, js in jobs.items()}
    search.total = sum(waiting.values())
    search.ctx.logger.info("Inner steps still to run: %s", waiting)
    search.tabular([j for n in jobs if n != "tcn" for j in jobs[n]])
    # The largest networks last would hide problems until the end, so trials run in planned order.
    search.network(jobs["tcn"])
    rows = []
    for name, plan in plans.items():
        for trial in plan:
            for number, (_, _, inner) in enumerate(folds, start=1):
                results = [search.store.get(search.key("inner", trial, a, b, search.horizon)) for a, b in inner]
                row = {"model": name, "trial": trial["trial"], "outer": number}
                if all(r["status"] == "complete" for r in results):
                    row |= {"status": "complete"} | score([r["metrics"] for r in results], search.cfg["evaluation"]["selection"])
                    row["epochs"] = np.mean([r["epochs"] for r in results]) if name == "tcn" else None
                else:
                    row |= {"status": "failed", "error": next(r["error"] for r in results if r["status"] == "failed")}
                rows.append(row)
    return pd.DataFrame(rows)


def judge(search: Search, folds: list, plans: dict, history: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Refit each family's choice on every outer fold. Outer results never influence a choice."""
    outcomes: dict[str, list[dict]] = {name: [] for name in [*plans, "average"]}
    choices = []
    other_horizon = next(h for h in search.cfg["backtest"]["target"]["candidate_horizons"] if h != search.horizon)
    outcomes |= {f"{name}_{other_horizon}h": [] for name in plans}
    for number, (train, window, _) in enumerate(folds, start=1):
        picked = {}
        for name, plan in plans.items():
            scored = history[(history["model"] == name) & (history["outer"] == number) & (history["status"] == "complete")]
            picked[name] = choose(scored.to_dict("records"))
            trial = plan[picked[name]["trial"]]
            outcomes[name].append(search.outer("outer", trial, train, window, search.horizon))
            outcomes[f"{name}_{other_horizon}h"].append(search.outer("outer", trial, train, window, other_horizon))
            choices.append({"outer": number, **{k: picked[name][k] for k in ("model", "trial", "score", "feasible")},
                            **trial["parameters"], **trial["strategy"]})  # fmt: skip
        partner = choose([picked[n] for n in plans if n != "tcn"])["model"]
        network = plans["tcn"][picked["tcn"]["trial"]]
        arrays = search.network_arrays(network, train, window)
        # The network's trading settings apply to the average.
        mixed = plans[partner][picked[partner]["trial"]] | {"strategy": network["strategy"], "average_with_trial": network["trial"]}
        outcomes["average"].append(search.outer(f"average with network {network['trial']}", mixed, train, window, search.horizon, arrays))
        search.ctx.logger.info("Outer fold %d judged", number)
    for name, results in outcomes.items():
        if failed := [r["error"] for r in results if r["status"] == "failed"]:
            raise RuntimeError(f"{name} failed on an outer fold: {failed[0]}")
    return outcomes, pd.DataFrame(choices)


def forecast_quality(study: Study, search: Search, folds: list, plans: dict, choices: pd.DataFrame, outcomes: dict) -> pd.DataFrame:
    """Accuracy against a constant forecast, and probabilities calibrated on inner forecasts."""
    truth = study.labels[f"target_{search.horizon}h"].to_numpy()
    settings, rng, rows = search.cfg["evaluation"]["bootstrap"], np.random.default_rng(search.ctx.seed), []
    for name in [*plans, "average"]:
        gains, ranks, brier, base = [], [], [], []
        for number, (_, window, inner) in enumerate(folds, start=1):
            outcome, y = outcomes[name][number - 1], truth[window.start : window.stop]
            f = np.array(outcome["forecasts"], dtype=float)
            ok = np.isfinite(f) & np.isfinite(y)
            gains.append((y[ok] - outcome["training_mean"]) ** 2 - (y[ok] - f[ok]) ** 2)
            ranks.append(pd.Series(f[ok]).corr(pd.Series(y[ok]), method="spearman") if np.std(f[ok]) > 0 else 0.0)
            if name != "average":
                trial = plans[name][int(choices[(choices["model"] == name) & (choices["outer"] == number)]["trial"].iloc[0])]
                stored = [search.store.get(search.key("inner", trial, a, b, search.horizon)) for a, b in inner]
                past = np.concatenate([np.array(s["forecasts"], dtype=float) for s in stored])
                known = np.concatenate([truth[b.start : b.stop] for _, b in inner])
                use = np.isfinite(past) & np.isfinite(known)
                scale = past[use].std() or 1.0
                model = LogisticRegression().fit(past[use, None] / scale, known[use] > 0)
                p = model.predict_proba(f[ok, None] / scale)[:, 1]
                brier.append(np.mean((p - (y[ok] > 0)) ** 2))
                base.append(np.mean(((known[use] > 0).mean() - (y[ok] > 0)) ** 2))
        gain = np.concatenate(gains)
        low, high = block_interval(gain, settings["block_bars"][1], settings["resamples"], settings["confidence"], rng)
        rows.append(
            {
                "model": name, "squared_error_gain": gain.mean() * 1e4, "low": low * 1e4, "high": high * 1e4,
                "median_rank_correlation": np.median(ranks), "folds_with_positive_correlation": int(np.sum(np.array(ranks) > 0)),
                "brier": np.mean(brier) if brier else None, "brier_of_constant": np.mean(base) if base else None,
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def momentum_hypothesis(study: Study, search: Search, folds: list) -> dict:
    """H1: a linear model with relative momentum only, against a constant forecast."""
    columns = [i for i, c in enumerate(study.features) if c.startswith("relative_momentum_")]
    truth, gains = study.labels[f"target_{search.horizon}h"].to_numpy(), []
    for train, window, _ in folds:
        p = prepare(study, train, search.horizon)
        model = Ridge(alpha=search.cfg["model"]["models"]["linear"]["alpha"]).fit(
            p.data.inputs[np.ix_(p.data.rows, columns)], truth[p.data.rows]
        )
        rows = np.arange(window.start, window.stop)
        rows = rows[p.decidable[rows] & np.isfinite(truth[rows])]
        forecast = model.predict(p.data.inputs[np.ix_(rows, columns)])
        gains.append((truth[rows] - truth[p.data.rows].mean()) ** 2 - (truth[rows] - forecast) ** 2)
    gain, settings = np.concatenate(gains), search.cfg["evaluation"]["bootstrap"]
    rng = np.random.default_rng(search.ctx.seed)
    intervals = {
        b: block_interval(gain, b, settings["resamples"], settings["confidence"], rng) for b in settings["block_bars"]
    }
    return {"gain": float(gain.mean()), "intervals": intervals, "folds_improved": sum(float(g.mean()) > 0 for g in gains)}


def compare(study: Study, search: Search, folds: list, outcomes: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fold metrics of models and benchmarks, and one line per method."""
    cfg, rows = search.cfg, []
    initial, days = cfg["project"]["capital"]["initial_xrp"], cfg["project"]["research"]["annualization_days"]
    for name, results in outcomes.items():
        rows += [{"method": name, "fold": i, **r["metrics"]} for i, r in enumerate(results, start=1)]
    for i, (_, window, _) in enumerate(folds, start=1):
        venue = study.venue.between(window.start, window.stop)
        usd = float(pd.Series(venue.xrp_close).dropna().iloc[-1])
        reference = {
            "hold_xrp": simulate(venue, benchmarks.hold_xrp_signals(len(window)), initial),
            "hold_btc": simulate(venue, benchmarks.hold_btc_signals(len(window)), initial),
            "fixed_50_50": simulate_balanced(venue, initial),
        }
        rows += [{"method": n, "fold": i, **performance(r, usd, days)} for n, r in reference.items()]
    table, lines = pd.DataFrame(rows), []
    for name, group in table.groupby("method", sort=False):
        s = score(group.to_dict("records"), cfg["evaluation"]["selection"])
        lines.append(
            {
                "method": name, "median_growth": s["median_growth"], "summed_growth": group["log_growth"].sum(),
                "positive_folds": int((group["log_growth"] > 0).sum()), "worst_drawdown": group["max_drawdown_xrp"].max(),
                "trades": int(group["rebalances"].sum()), "time_in_btc": group["time_in_btc"].mean(),
                "score": s["score"], "feasible": s["feasible"],
            }
        )  # fmt: skip
    return table, pd.DataFrame(lines)


def draw(ctx: RunContext, study: Study, folds: list, table: pd.DataFrame, outcomes: dict) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.4), width_ratios=[1, 1.15])
    names, x = list(COLORS), np.arange(len(folds))
    width = 0.8 / len(names)
    for k, name in enumerate(names):
        growth = table[table["method"] == name].sort_values("fold")["log_growth"]
        left.bar(x + (k - (len(names) - 1) / 2) * width, growth, width * 0.9, color=COLORS[name])
    left.axhline(0, color=INK, linewidth=1)
    left.set_xticks(x, [f"Fold {i + 1}" for i in x])
    left.set_ylabel("log growth in XRP; 0 equals holding XRP", color=MUTED, fontsize=9)
    left.set_title("Outer folds, after costs", loc="left", fontsize=12, color=INK)
    index = study.venue.index
    for name in names:
        pieces, level = [], 0.0
        for (_, window, _), result in zip(folds, outcomes[name]):
            days = index[window.start : window.stop].floor("1D").unique()
            path = level + np.cumsum(result["daily_growth"])
            pieces.append(pd.Series(path, index=days))
            level = path[-1]
        curve = pd.concat(pieces)
        right.plot(curve.index, curve, color=COLORS[name], linewidth=1.8, label=LABELS[name])
    right.axhline(0, color=INK, linewidth=1)
    right.set_title("Cumulative log growth, folds joined", loc="left", fontsize=12, color=INK)
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.legend(*right.get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(ctx.figures / "models_compared.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(ctx: RunContext, cfg: dict, history: pd.DataFrame, choices: pd.DataFrame, summary: pd.DataFrame,
                 table: pd.DataFrame, quality: pd.DataFrame, h1: dict, candidate: dict) -> None:  # fmt: skip
    growth = {"median_growth": "+.3f", "summed_growth": "+.2f", "worst_drawdown": ".0%", "time_in_btc": ".0%", "score": "+.3f"}
    folds = table[table["method"].isin([*COLORS, "fixed_50_50", "hold_btc"])]
    folds = folds.pivot(index="fold", columns="method", values="log_growth").reset_index()
    failed = history[history["status"] == "failed"]
    middle = cfg["evaluation"]["bootstrap"]["block_bars"][1]
    low, high = h1["intervals"][middle]
    clear = all(lo > 0 for lo, _ in h1["intervals"].values())
    counts = history.groupby("model", sort=False)["trial"].nunique()
    feasible = history[history["status"] == "complete"].groupby("model", sort=False)["feasible"].sum()
    picks = choices[["outer", "model", "trial", "score", "feasible", "cost_multiple", "buy_margin_bps", "sell_margin_bps", "min_holding_bars"]]
    (ctx.reports / "selection_report.md").write_text(
        f"""# Trials and choices

{int(counts.sum())} parameter sets were tried on three inner folds of each outer fold: {", ".join(f"{n} {c}" for n, c in counts.items())}.
Failed evaluations: {len(failed)}. The full history is in `outputs/{ctx.run_id}/trial_history.csv`.

Parameter sets that met the drawdown and trade-count limits, summed over the six outer folds: {", ".join(f"{n} {int(c)}" for n, c in feasible.items())}.

## Chosen on inner folds

{md_table(picks, {"score": "+.3f", "buy_margin_bps": ".0f", "sell_margin_bps": ".0f"})}

`Feasible: no` means that no parameter set met the limits, and the best score was used instead.
""",
        encoding="utf-8",
    )
    (ctx.reports / "phase_report.md").write_text(
        f"""# Phase 07 report: neural network and comparison models

## Actual observations

- {int(counts.sum())} parameter sets were evaluated, as planned before the first one was trained. {len(failed)} evaluations failed.
- Choices were made on inner folds only. The results below come from outer folds that played no part in them.

## Calculated metrics

### Six outer folds, after costs

{md_table(summary, growth)}

Growth is the logarithm of final over initial XRP, so 0 equals holding XRP. Names ending in `h` use another horizon with the
same settings. `Score` is the selection score from the configuration.

### Log growth by fold

{md_table(folds, {c: "+.2f" for c in folds if c != "fold"})}

### Forecast quality

{md_table(quality, {"squared_error_gain": "+.4f", "low": "+.4f", "high": "+.4f", "median_rank_correlation": "+.3f", "brier": ".4f", "brier_of_constant": ".4f"})}

`Squared error gain` is the improvement over forecasting the training average, in units of 0.0001, with a 95% interval.
Positive is better. Brier scores rate the probability that BTC wins, and lower is better.

## Assumptions

- Base costs of 27 bps per rotation through USDT.
- Probabilities are calibrated from each model's own inner-fold forecasts instead of separate classifiers.

## Hypotheses

**H1, relative momentum predicts relative returns.** Gain in squared error over a constant: {h1["gain"] * 1e4:+.4f} x 0.0001, 95% interval
{low * 1e4:+.4f} to {high * 1e4:+.4f} with {middle}-hour blocks, better in {h1["folds_improved"]} of 6 folds. The interval is above zero for every
block length: {"yes" if clear else "no"}. The verdict follows in Phase 08 after correction for ten hypotheses.

## Unavailable information

- Whether the result is robust. Seeds, higher costs and removal of input groups are tested in Phase 08.

## Limitations and unresolved issues

- **Candidate for Phase 08: {LABELS.get(candidate["method"], candidate["method"])}**, the best score on outer folds{"" if candidate["feasible"] else ", although it breaks a selection limit"}. Choosing the best of four
  methods on these folds makes its result look better than it is.
- Each outer fold may choose different parameters, so this judges the procedure and not one fixed model.
- Folds start with 10,000 XRP each. The joined curve is a display, not one continuous account.

## Reproduction

```bash
python run_phase.py --phase 7 --approved-by NAME --approval-note "WHAT WAS APPROVED" --override-gate "REASON"
```

Finished trials are read from `checkpoints/`. Move that folder away to train everything again.
""",
        encoding="utf-8",
    )


def main(ctx: RunContext) -> None:
    cfg = load_all(ctx.root)
    stay_awake(ctx)
    search = Search(ctx, cfg)
    study = load_study(ctx.root, search.states)
    walk = cfg["project"]["walk_forward"]
    folds = list(
        nested_walk_forward(
            len(study.features), outer_folds=walk["outer_folds"], inner_folds=walk["inner_folds"],
            min_train=walk["min_train_bars"], label_span=label_span_bars(cfg["backtest"]), embargo=walk["embargo_bars"],
            scheme=walk["primary_scheme"], inner_min_train_fraction=walk["inner_min_train_fraction"],
        )
    )  # fmt: skip
    plans = {m: planned_trials(cfg["optimization"], m, ctx.seed) for m in cfg["optimization"]["search"]["trials"]}

    history = search_all(search, folds, plans)
    outcomes, choices = judge(search, folds, plans, history)
    quality = forecast_quality(study, search, folds, plans, choices, outcomes)
    h1 = momentum_hypothesis(study, search, folds)
    table, summary = compare(study, search, folds, outcomes)
    candidate = choose(summary[summary["method"].isin(list(COLORS))].to_dict("records"))
    ctx.logger.info("Candidate: %s", candidate)

    for name, frame in {"trial_history": history, "choices": choices, "forecast_quality": quality,
                        "outer_folds": table, "summary": summary}.items():  # fmt: skip
        frame.to_csv(ctx.outputs / f"{name}.csv", index=False)
    (ctx.outputs / "outer_results.json").write_text(json.dumps(outcomes) + "\n", encoding="utf-8")
    decisions = {"candidate": candidate, "H1": h1, "search_version": search.version}
    (ctx.outputs / "decisions.json").write_text(json.dumps(decisions, indent=2, default=str) + "\n", encoding="utf-8")
    draw(ctx, study, folds, table, outcomes)
    write_report(ctx, cfg, history, choices, summary, table, quality, h1, candidate)
