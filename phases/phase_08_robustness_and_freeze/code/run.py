"""Phase 08: stress tests of the candidate, verdicts on H1 to H10, Gate 2, and the freeze if it passes.

Settings are never tuned here. Every model uses the settings that Phase 07 chose on inner folds. Finished
trainings are stored in `checkpoints/`, so an interrupted run continues from there.
"""

from __future__ import annotations

import json
from concurrent.futures import as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.data.load import load_partition
from src.evaluation import statistics as st
from src.evaluation.gates import evaluate_g2
from src.evaluation.metrics import performance
from src.evaluation.replay import holding_periods, replay, spell_gains
from src.evaluation.stress import STATE, group_columns, moved, run_variant
from src.models.checkpoint import TrialStore
from src.models.isolated import isolated_pool
from src.optimization.nested import load_study, prepare
from src.optimization.trials import planned_trials
from src.portfolio.benchmarks import random_timing, spell_growth
from src.portfolio.simulator import venue_from_market
from src.utils import phase_state
from src.utils.config import label_span_bars, load_all
from src.utils.run_context import RunContext, sha256_files
from src.validation.final_test_lock import freeze_specification
from src.validation.splits import nested_walk_forward

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
NAMES = {"tcn": "Neural network (TCN)", "lightgbm": "LightGBM", "linear": "Linear", "average": "Average"}
GROUP_NAMES = {
    "price_momentum": "Price and momentum", "risk_volatility": "Risk and volatility",
    "statistical_relations": "Relations", "order_flow_volume": "Order flow and volume",
    "derivatives": "Derivatives", "market_regime": "Market regime", "portfolio_state": "Portfolio state",
    "onchain_columns": "On-chain columns only",
}  # fmt: skip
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


class Evidence:
    """What Phase 07 left behind."""

    def __init__(self, ctx: RunContext, cfg: dict) -> None:
        run = phase_state.load_state(ctx.root)["phases"]["7"]["run_id"]
        self.home = ctx.root / "phases" / "phase_07_nested_model_search"
        self.folder, self.run = self.home / "outputs" / run, run
        self.outer = json.loads((self.folder / "outer_results.json").read_text(encoding="utf-8"))
        decisions = json.loads((self.folder / "decisions.json").read_text(encoding="utf-8"))
        self.candidate, self.version = decisions["candidate"]["method"], decisions["search_version"]
        self.stored_h1 = decisions["H1"]
        self.choices = pd.read_csv(self.folder / "choices.csv")
        self.history = pd.read_csv(self.folder / "trial_history.csv")
        self.folds = pd.read_csv(self.folder / "outer_folds.csv")
        self.plans = {m: planned_trials(cfg["optimization"], m, ctx.seed) for m in cfg["optimization"]["search"]["trials"]}

    def chosen(self, model: str, fold: int) -> dict:
        row = self.choices[(self.choices["model"] == model) & (self.choices["outer"] == fold)]
        return self.plans[model][int(row["trial"].iloc[0])]

    def growth(self, method: str) -> np.ndarray:
        return np.concatenate([r["daily_growth"] for r in self.outer[method]])

    def benchmark(self, name: str) -> float:
        return float(self.folds.loc[self.folds["method"] == name, "log_growth"].sum())

    def trial_growth(self, folds: list) -> list[np.ndarray]:
        """For each outer fold, the daily growth of every trial over its inner validation windows."""
        found = {}
        for path in (self.home / "checkpoints" / "trials").glob("*.json"):
            content = json.loads(path.read_text(encoding="utf-8"))
            key = content["key"]
            if key["kind"] == "inner" and key["version"] == self.version and content["result"]["status"] == "complete":
                found[key["model"], key["trial"], *key["train"], *key["window"]] = content["result"]["daily_growth"]
        matrices = []
        for _, _, inner in folds:
            columns = [
                np.concatenate([found[m, t["trial"], a.start, a.stop, b.start, b.stop] for a, b in inner])
                for m, plan in self.plans.items() for t in plan
            ]  # fmt: skip
            matrices.append(np.column_stack(columns))
        return matrices


class Runner:
    """Trains variants on the outer folds, LightGBM and linear models in parallel, networks one by one."""

    def __init__(self, ctx: RunContext, cfg: dict, evidence: Evidence, folds: list) -> None:
        self.ctx, self.folds, self.evidence = ctx, folds, evidence
        self.home = ctx.phase_dir / "checkpoints"
        self.store, self.states = TrialStore(self.home / "trials"), self.home / "training_states.npy"
        self.horizon = cfg["backtest"]["target"]["horizon_bars"]
        code = [ctx.root / "src" / "evaluation" / "stress.py"]
        self.version = evidence.version + sha256_files(code)[:8]
        self.jobs: dict[tuple, dict] = {}

    def plan(self, name: tuple, model: str, seed: int, removed: str | None = None, change=None, rolling: int = 0) -> None:
        """Register one variant for all outer folds."""
        for fold, (train, window, _) in enumerate(self.folds, start=1):
            trial = self.evidence.chosen(model, fold)
            trial = change(trial, fold) if change else trial
            begin = max(train.start, train.stop - rolling) if rolling else train.start
            self.jobs[*name, fold] = {
                "version": self.version, "model": trial["model"], "parameters": trial["parameters"],
                "strategy": trial["strategy"], "train": [begin, train.stop], "window": [window.start, window.stop],
                "horizon": self.horizon, "seed": seed, "removed": removed,
            }  # fmt: skip

    def arguments(self, job: dict) -> tuple:
        trial = {k: job[k] for k in ("model", "parameters", "strategy")}
        return (self.ctx.root, self.states, trial, range(*job["train"]), range(*job["window"]),
                job["horizon"], job["seed"], job["removed"])  # fmt: skip

    def run(self) -> None:
        waiting = {self.store.path(j).name: j for j in self.jobs.values() if self.store.get(j) is None}
        networks = [j for j in waiting.values() if j["model"] == "tcn"]
        others = [j for j in waiting.values() if j["model"] != "tcn"]
        self.ctx.logger.info("Trainings still to run: %d comparison models, %d networks", len(others), len(networks))
        with isolated_pool(WORKERS) as pool:
            futures = {pool.submit(run_variant, *self.arguments(j)): j for j in others}
            for n, future in enumerate(as_completed(futures), start=1):
                self.store.run(futures[future], future.result)
                if n % 50 == 0:
                    self.ctx.logger.info("Comparison models: %d of %d", n, len(others))
        for n, job in enumerate(networks, start=1):
            checkpoint = self.home / "networks" / f"{self.store.path(job).stem}.pt"
            self.store.run(job, lambda: run_variant(*self.arguments(job), checkpoint))
            checkpoint.unlink(missing_ok=True)
            if n % 6 == 0:
                self.ctx.logger.info("Networks: %d of %d", n, len(networks))
        failed = [r["error"] for j in self.jobs.values() if (r := self.store.get(j))["status"] == "failed"]
        if failed:
            raise RuntimeError(f"{len(failed)} trainings failed: {failed[0]}")

    def daily(self, *name) -> list[np.ndarray]:
        return [np.array(self.store.get(self.jobs[*name, f])["daily_growth"]) for f in range(1, len(self.folds) + 1)]

    def growth(self, *name) -> float:
        return float(sum(d.sum() for d in self.daily(*name)))

    def average(self, names: list[tuple]) -> list[np.ndarray]:
        return [np.mean(parts, axis=0) for parts in zip(*(self.daily(*n) for n in names))]


def plan_everything(runner: Runner, cfg: dict, evidence: Evidence) -> None:
    seeds, main = cfg["project"]["reproducibility"]["robustness_seeds"], evidence.candidate
    base_seed, ablation = runner.ctx.seed, cfg["evaluation"]["group_ablation"]["models"]
    for model in ablation:
        for seed in seeds:
            runner.plan(("seed", model, seed), model, seed)
    for removed in GROUP_NAMES:
        for seed in seeds:
            runner.plan(("removed", main, removed, seed), main, seed, removed)
        for model in ablation:
            if model != main:  # one seed, because networks are slow
                runner.plan(("removed", model, removed, base_seed), model, base_seed, removed)
    rule = cfg["backtest"]["trading_rule"]
    default = {k: rule[k] for k in ("cost_multiple", "buy_margin_bps", "sell_margin_bps", "min_holding_bars")}
    for seed in seeds:
        runner.plan(("default rule", main, seed), main, seed, change=lambda t, _: t | {"strategy": default})
    check = cfg["evaluation"]["selection"]["neighbourhood_check"]
    for sign in (-1, 1):
        factor = 1 + sign * check["perturbation"]
        runner.plan(("moved", main, sign), main, base_seed, change=lambda t, _, f=factor: moved(t, f))
    ranked = evidence.history[(evidence.history["model"] == main) & (evidence.history["status"] == "complete")]
    ranked = ranked.sort_values(["feasible", "score"], ascending=False, kind="stable")
    for place in range(check["top_trials"]):
        best = {f: int(g["trial"].iloc[place]) for f, g in ranked.groupby("outer")}
        runner.plan(("place", main, place), main, base_seed, change=lambda _, f, b=best: evidence.plans[main][b[f]])
    runner.plan(("rolling", main), main, base_seed, rolling=cfg["project"]["walk_forward"]["min_train_bars"])


def cost_stress(study, cfg: dict, market: pd.DataFrame, evidence: Evidence, folds: list) -> pd.DataFrame:
    """The candidate's recorded trades at other costs and through the other route."""
    initial, days, rows = cfg["project"]["capital"]["initial_xrp"], cfg["project"]["research"]["annualization_days"], []
    for route in cfg["backtest"]["execution"]["routes"]:
        for multiplier in cfg["backtest"]["execution"]["stress_multipliers"]:
            whole = venue_from_market(market, cfg, route=route, multiplier=multiplier)
            for fold, (_, window, _) in enumerate(folds, start=1):
                venue = whole.between(window.start, window.stop)
                result = replay(venue, evidence.outer[evidence.candidate][fold - 1]["trades"], initial)
                growth = performance(result, 1.0, days)["log_growth"]
                rows.append({"route": route, "multiplier": multiplier, "fold": fold, "log_growth": growth})
                original = evidence.outer[evidence.candidate][fold - 1]["metrics"]["log_growth"]
                if route == cfg["backtest"]["execution"]["route"] and multiplier == 1 and abs(growth - original) > 1e-9:
                    raise RuntimeError(f"Replaying fold {fold} does not reproduce Phase 07")
    return pd.DataFrame(rows)


def spells_and_timing(study, cfg: dict, evidence: Evidence, folds: list, seed: int) -> tuple[pd.DataFrame, float]:
    """Gain of each BTC holding period, and the percentile against random timing."""
    rng, count = np.random.default_rng(seed), cfg["evaluation"]["random_timing"]["simulations"]
    spells, actual, chance = [], 0.0, np.zeros(count)
    for fold, (_, window, _) in enumerate(folds, start=1):
        venue = study.venue.between(window.start, window.stop)
        result = replay(venue, evidence.outer[evidence.candidate][fold - 1]["trades"], cfg["project"]["capital"]["initial_xrp"])
        spells.append(spell_gains(venue, result).assign(fold=fold))
        entries, exits = holding_periods(result)
        actual += float(spell_growth(venue, entries, exits))
        chance += random_timing(venue, entries, exits, count, rng)
    return pd.concat(spells, ignore_index=True), float((chance < actual).mean() * 100)


def hourly_gain(study, evidence: Evidence, folds: list, method: str, horizon: int) -> dict[str, np.ndarray]:
    """Forecast errors on the outer folds. Positive gain means better than the training average."""
    truth, parts = study.labels[f"target_{horizon}h"].to_numpy(), []
    for (_, window, _), outcome in zip(folds, evidence.outer[method]):
        rows = np.arange(window.start, window.stop)
        parts.append((rows, truth[rows], np.array(outcome["forecasts"], dtype=float), np.full(len(rows), outcome["training_mean"])))
    rows, y, f, c = (np.concatenate(p) for p in zip(*parts))
    ok = np.isfinite(y) & np.isfinite(f)
    rows, y, f, c = rows[ok], y[ok], f[ok], c[ok]
    # Clark-West: a larger model that is useless adds noise, which the last term removes.
    return {"rows": rows, "gain": (y - c) ** 2 - (y - f) ** 2, "adjusted": (y - c) ** 2 - (y - f) ** 2 + (c - f) ** 2,
            "error": (y - f) ** 2}  # fmt: skip


def momentum_gain(study, cfg: dict, folds: list, horizon: int) -> np.ndarray:
    """H1: a linear model that sees relative momentum only, against the training average."""
    columns = [i for i, c in enumerate(study.features) if c.startswith("relative_momentum_")]
    truth, gains = study.labels[f"target_{horizon}h"].to_numpy(), []
    for train, window, _ in folds:
        p = prepare(study, train, horizon)
        alpha = cfg["model"]["models"]["linear"]["alpha"]
        model = Ridge(alpha=alpha).fit(p.data.inputs[np.ix_(p.data.rows, columns)], truth[p.data.rows])
        rows = np.arange(window.start, window.stop)
        rows = rows[p.decidable[rows] & np.isfinite(truth[rows])]
        forecast = model.predict(p.data.inputs[np.ix_(rows, columns)])
        gains.append((truth[rows] - truth[p.data.rows].mean()) ** 2 - (truth[rows] - forecast) ** 2)
    return np.concatenate(gains)


def test_hypotheses(study, cfg: dict, evidence: Evidence, runner: Runner, folds: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Provisional verdicts, corrected together. Growth effects are per fold."""
    settings, seed, main = cfg["evaluation"]["bootstrap"], runner.ctx.seed, evidence.candidate
    seeds = cfg["project"]["reproducibility"]["robustness_seeds"]
    hours, days = settings["block_bars"], [b // 24 for b in settings["block_bars"]]
    models = {m: runner.average([("seed", m, s) for s in seeds]) for m in cfg["evaluation"]["group_ablation"]["models"]}
    length = len(np.concatenate(models[main])) / len(folds)

    def growth_test(better: list[np.ndarray], worse: list[np.ndarray], null: float = 0.0, use=slice(None)) -> dict:
        """Effect and intervals in log growth per fold."""
        difference = np.concatenate(better[use]) - np.concatenate(worse[use])
        return st.block_test(difference * length, days, settings, seed, null)

    results, removal = {}, []
    gain = momentum_gain(study, cfg, folds, runner.horizon)
    if abs(gain.mean() - evidence.stored_h1["gain"]) > 1e-12:
        raise RuntimeError("H1 differs from Phase 07")
    results["H1"] = st.block_test(gain * 1e4, hours, settings, seed) | {"unit": "squared error x 10,000"}

    columns = group_columns(study.cfg["feature"])
    learned = [f for f, r in enumerate(evidence.outer[main]) if set(columns["derivatives"]) - set(r["neutral_columns"])]
    kept = {"derivatives": slice(min(learned), None)}
    for group in GROUP_NAMES:
        use, line = kept.get(group, slice(None)), {"group": group}
        reduced = runner.average([("removed", main, group, s) for s in seeds])
        test = growth_test(models[main], reduced, use=use)
        line |= {"value_per_fold": test["estimate"], "low": test["intervals"][days[1]][0], "high": test["intervals"][days[1]][1], "p": test["p"]}
        for other in models:
            if other != main:
                full = [np.array(r["daily_growth"]) for r in evidence.outer[other]]
                second = growth_test(full, runner.daily("removed", other, group, runner.ctx.seed), use=use)
                line |= {f"{other}_value_per_fold": second["estimate"], f"{other}_p": second["p"]}
        removal.append(line)
        if group in (claims := {"order_flow_volume": "H2", "derivatives": "H3", "onchain_columns": "H8", "market_regime": "H9", STATE: "H10"}):
            results[claims[group]] = test | {"unit": "log growth per fold"}

    errors = hourly_gain(study, evidence, folds, main, runner.horizon)
    volatility = next(c for c in study.features if c.startswith("btc_vol_percentile"))
    high = study.features[volatility].to_numpy()[errors["rows"]] > 0.5
    results["H4"] = st.regime_difference(errors["gain"] * 1e4, high, hours, settings, seed) | {"unit": "squared error x 10,000"}

    average = [np.array(r["daily_growth"]) for r in evidence.outer["average"]]
    first = {m: [np.array(r["daily_growth"]) for r in evidence.outer[m]] for m in evidence.plans}
    rival = models[main] if main != "tcn" else models["lightgbm"]
    options = [growth_test(models["tcn"], rival), growth_test(average, first["lightgbm" if main == "tcn" else main])]
    best = min(options, key=lambda o: (o["estimate"] <= 0, o["p"]))
    results["H5"] = best | {"p": min(1.0, 2 * best["p"]), "unit": "log growth per fold"}
    results["H6"] = growth_test(models[main], runner.average([("default rule", main, s) for s in seeds])) | {"unit": "log growth per fold"}
    margin = 0.02
    complexity = [growth_test(models[m], first["linear"], null=margin) for m in models]
    results["H7"] = max(complexity, key=lambda o: o["intervals"][days[1]][1]) | {"unit": "log growth per fold"}
    results["H7"]["p"] = max(o["p"] for o in complexity)

    hurdles = [c.cost_multiple * 27 + c.buy_margin_bps for c in evidence.choices[evidence.choices["model"] == main].itertuples()]
    stable = max(hurdles) <= 2 * min(hurdles)
    results = {f"H{i}": results[f"H{i}"] for i in range(1, 11)}
    adjusted, rows = st.holm({h: r["p"] for h, r in results.items()}), []
    for name, r in results.items():
        intervals = list(r["intervals"].values())
        if name == "H7":
            claimed, opposite = all(hi < margin for _, hi in intervals), all(lo > margin for lo, _ in intervals)
        else:
            claimed, opposite = all(lo > 0 for lo, _ in intervals), all(hi < 0 for _, hi in intervals)
        if name == "H4":  # either direction shows dependence on the regime
            claimed, opposite = claimed or opposite, False
        if name == "H6":
            claimed = claimed and stable
        verdict = "supported" if claimed and adjusted[name] < 0.05 else "not supported" if opposite else "inconclusive"
        low, high_end = intervals[1]
        rows.append({"id": name, "effect": r["estimate"], "low": low, "high": high_end, "unit": r["unit"],
                     "p": r["p"], "p_holm": adjusted[name], "verdict": verdict})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(removal)


def by_period(study, evidence: Evidence, folds: list) -> pd.DataFrame:
    """Growth of the candidate by year and by market condition known at the start of each day."""
    index = study.venue.index
    days = pd.DatetimeIndex(np.concatenate([index[w.start : w.stop].floor("1D").unique() for _, w, _ in folds]))
    frame = pd.DataFrame({"growth": evidence.growth(evidence.candidate), "day": days})
    known = study.features.set_axis(index).ffill()
    at_start = known.reindex(pd.DatetimeIndex(frame["day"]).tz_localize(index.tz) if days.tz is None else days)
    pick = {p: next(c for c in study.features if c.startswith(p)) for p in ("btc_vol_percentile", "btc_trend")}
    volatile = at_start[pick["btc_vol_percentile"]].to_numpy() > 0.5
    rising = at_start[pick["btc_trend"]].to_numpy() > 0
    groups = [(str(y), days.year == y) for y in sorted(set(days.year))]
    groups += [("BTC volatility above median", volatile), ("BTC volatility below median", ~volatile),
               ("BTC above its trend", rising), ("BTC below its trend", ~rising)]  # fmt: skip
    return pd.DataFrame([{"period": n, "days": int(np.sum(m)), "log_growth": float(frame["growth"][m].sum())} for n, m in groups])


def draw(ctx: RunContext, removal: pd.DataFrame, seeds: dict, main: str, reference: float) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.4), width_ratios=[1, 1.25])
    for y, (model, values) in enumerate(seeds.items()):
        color = BLUE if model == "tcn" else ORANGE
        left.scatter(values, [y] * len(values), s=90, color=color, edgecolor="white", linewidth=1.2, zorder=3)
        left.annotate(NAMES[model], (np.mean(values), y), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=9.5)
    left.axvline(0, color=INK, linewidth=1)
    left.axvline(reference, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    left.annotate("50/50", (reference, len(seeds) - 0.45), xytext=(5, 0), textcoords="offset points", color=MUTED, fontsize=9)
    left.set_ylim(-0.6, len(seeds) - 0.3)
    left.set_yticks([])
    left.set_title("Same settings, five seeds", loc="left", fontsize=12, color=INK)
    left.set_xlabel("log growth summed over six folds; 0 equals holding XRP", color=MUTED, fontsize=9)
    table = removal.iloc[::-1].reset_index(drop=True)
    right.hlines(table.index, table["low"], table["high"], color="#c9c9c9", linewidth=5, zorder=2)
    right.scatter(table["value_per_fold"], table.index, s=80, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=3)
    right.axvline(0, color=INK, linewidth=1)
    right.set_yticks(table.index, [GROUP_NAMES[g] for g in table["group"]])
    right.set_title(f"Value of each input group in {NAMES[main]}", loc="left", fontsize=12, color=INK)
    right.set_xlabel("log growth per fold lost by removing it, with 95% interval", color=MUTED, fontsize=9)
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0, labelsize=9.5)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ctx.figures / "robustness.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def specification(ctx: RunContext, cfg: dict, evidence: Evidence) -> dict:
    """What Phase 09 may use. The final fit repeats this procedure on the whole development period."""
    code = sorted(p for p in (ctx.root / "src").rglob("*.py"))
    return {
        "candidate": evidence.candidate, "phase_07_run": evidence.run, "phase_08_run": ctx.run_id,
        "procedure": "choose on inner folds of the whole development period, refit once, trade the test period",
        "trials": evidence.plans[evidence.candidate], "configuration": cfg, "code_sha256": sha256_files(code),
    }  # fmt: skip


def write_report(ctx: RunContext, gate: dict, parts: dict) -> None:
    main, luck = NAMES[parts["main"]], parts["luck"]
    seeds = pd.DataFrame([{"model": NAMES[m], **{f"seed_{s}": g for s, g in v.items()}} for m, v in parts["seeds"].items()])
    costs = parts["costs"].groupby(["route", "multiplier"], sort=False)["log_growth"].sum().unstack("route").reset_index()
    signed = "+.2f"
    removal = parts["removal"].assign(group=[GROUP_NAMES[g] for g in parts["removal"]["group"]])
    ending = (
        f"The specification is frozen in `models/metadata/final_specification.json` (SHA-256 `{parts['frozen']}`)."
        if parts["frozen"]
        else "Nothing was frozen, and the final test stays locked. The plan is to report the negative result in Phase 10."
    )
    (ctx.reports / "phase_report.md").write_text(
        f"""# Phase 08 report: robustness and Gate 2

**Gate 2: {"passed" if gate["passed"] else "failed"}.** {gate["evidence"].capitalize()}. {ending}

## Actual observations

- {parts["trainings"]} models were retrained with settings chosen in Phase 07. No setting was tuned here.
- The candidate is {main}, from run `{parts["run"]}`.

## Calculated metrics

### Gate 2

{md_table(pd.DataFrame(gate["table"]), {"value": ".3g"})}

Growth is log XRP growth summed over the six outer folds, so 0 equals holding XRP.

### Seeds

{md_table(seeds, {c: signed for c in seeds if c != "model"})}

### Trading costs

The same trades at higher costs, for each route.

{md_table(costs, {c: signed for c in costs if c != "multiplier"})}

### Other variations

{md_table(parts["variations"], {"log_growth": signed})}

### By year and market condition

{md_table(parts["periods"], {"log_growth": signed})}

### Value of each input group

Growth per fold lost by removing the group, with a 95% interval. Positive means that the group helped.

{md_table(removal, {c: "+.3f" if "value" in c or c in ("low", "high") else ".2f" for c in removal if c != "group"})}

{main} uses five seeds, the other model one.

### Luck and overfitting

{md_table(luck, {"value": ".3g"})}

### Forecast comparison

{md_table(parts["forecasts"], {"t": "+.2f"})}

t is robust to autocorrelation. Against the constant it includes the Clark-West adjustment. Positive favours the first.

## Assumptions

- The Gate 2 definitions were written after Phase 07 was seen, but before this phase computed anything.
- Seeds change the model and the order of training, not the market period.

## Hypotheses

Provisional verdicts on development data. p-values are corrected for ten tests.

{md_table(parts["verdicts"], {"effect": "+.3f", "low": "+.3f", "high": "+.3f", "p": ".3f", "p_holm": ".3f"})}

`Inconclusive` does not mean that there is no effect.

## Unavailable information

- Performance in the test period. It was not read.

## Limitations and unresolved issues

- Six folds and few trades give wide intervals, so only large effects can be found.
- The candidate was chosen on the same outer folds that are used here, which favours it.
- Phase 01, the literature review, has not been done. Its evidence is not part of the verdicts.

## Reproduction

```bash
python run_phase.py --phase 8 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
""",
        encoding="utf-8",
    )


def main(ctx: RunContext) -> dict:
    cfg = load_all(ctx.root)
    evidence = Evidence(ctx, cfg)
    if evidence.candidate not in cfg["evaluation"]["group_ablation"]["models"]:
        raise RuntimeError(f"No stress plan exists for the candidate {evidence.candidate}")
    walk, main_model = cfg["project"]["walk_forward"], evidence.candidate
    states = ctx.phase_dir / "checkpoints" / "training_states.npy"
    states.parent.mkdir(exist_ok=True)
    study = load_study(ctx.root, states)
    folds = list(
        nested_walk_forward(
            len(study.features), outer_folds=walk["outer_folds"], inner_folds=walk["inner_folds"],
            min_train=walk["min_train_bars"], label_span=label_span_bars(cfg["backtest"]), embargo=walk["embargo_bars"],
            scheme=walk["primary_scheme"], inner_min_train_fraction=walk["inner_min_train_fraction"],
        )
    )  # fmt: skip
    runner = Runner(ctx, cfg, evidence, folds)
    plan_everything(runner, cfg, evidence)
    runner.run()

    market = load_partition("market_1h", "development", 7, ctx.root)
    market = market[market["open_time"] >= study.venue.index[0]].reset_index(drop=True)
    costs = cost_stress(study, cfg, market, evidence, folds)
    spells, percentile = spells_and_timing(study, cfg, evidence, folds, ctx.seed)
    seeds = {
        m: {s: runner.growth("seed", m, s) for s in cfg["project"]["reproducibility"]["robustness_seeds"]}
        for m in cfg["evaluation"]["group_ablation"]["models"]
    }
    settings = cfg["evaluation"]["bootstrap"]
    matrices = evidence.trial_growth(folds)
    overfitting = [st.overfitting_probability(m, cfg["evaluation"]["overfitting"]["blocks"]) for m in matrices]
    reality = [st.reality_check(m, 7, settings["resamples"], ctx.seed) for m in matrices]
    with np.errstate(invalid="ignore"):
        variance = np.mean([np.nanvar(m.mean(axis=0) / m.std(axis=0)) for m in matrices])
    daily, total = evidence.growth(main_model), sum(len(p) for p in evidence.plans.values())

    criteria = cfg["evaluation"]["gates"]["G2"]["criteria"]
    growth = sum(r["metrics"]["log_growth"] for r in evidence.outer[main_model])
    route = cfg["backtest"]["execution"]["route"]
    stressed = costs[(costs["route"] == route) & (costs["multiplier"] == criteria["profitable_at_cost_multiplier"])]
    best = spells["log_growth"].nlargest(criteria["profitable_without_best_trades"]).clip(lower=0).sum()
    gate = evaluate_g2(
        growth, {b: evidence.benchmark(b) for b in criteria["beats"]}, float(stressed["log_growth"].sum()), float(growth - best),
        list(seeds[main_model].values()), float(np.mean(overfitting)),
        sum(int(r["metrics"]["rebalances"]) for r in evidence.outer[main_model]), criteria,
    )  # fmt: skip
    ctx.logger.info("Gate 2 %s. %s", "passed" if gate["passed"] else "failed", gate["evidence"])

    verdicts, removal = test_hypotheses(study, cfg, evidence, runner, folds)
    variations = [("Phase 07 settings", growth), ("All settings 10% lower", runner.growth("moved", main_model, -1)),
                  ("All settings 10% higher", runner.growth("moved", main_model, 1))]  # fmt: skip
    variations += [(f"Number {p + 1} on inner folds", runner.growth("place", main_model, p))
                   for p in range(cfg["evaluation"]["selection"]["neighbourhood_check"]["top_trials"])]  # fmt: skip
    seed_list = cfg["project"]["reproducibility"]["robustness_seeds"]
    variations += [("Untuned trading rule, mean of five seeds", np.mean([runner.growth("default rule", main_model, s) for s in seed_list])),
                   ("Training on the last two years only", runner.growth("rolling", main_model))]  # fmt: skip
    ratio_test = st.block_test(daily, [b // 24 for b in settings["block_bars"]], settings, ctx.seed)
    luck = pd.DataFrame(
        [("Percentile against random timing", percentile), ("Probability of overfitting, mean of six folds", np.mean(overfitting)),
         ("Reality Check p-value, median of six folds", np.median(reality)),
         (f"Deflated Sharpe probability, {total} trials", st.deflated_sharpe(daily, float(variance), total)),
         ("p-value of growth above holding XRP", ratio_test["p"])], columns=["measure", "value"],
    )  # fmt: skip
    errors = {m: hourly_gain(study, evidence, folds, m, runner.horizon) for m in ("linear", "lightgbm", "tcn", "average")}
    lags = 2 * runner.horizon
    forecasts = [(f"{NAMES[m]} against a constant", st.robust_t(e["adjusted"], lags)) for m, e in errors.items()]
    forecasts.append(("TCN against LightGBM", st.robust_t(errors["lightgbm"]["error"] - errors["tcn"]["error"], lags)))

    frozen = freeze_specification(ctx.root, specification(ctx, cfg, evidence)) if gate["passed"] else None
    parts = {
        "main": main_model, "run": evidence.run, "trainings": len(runner.jobs), "seeds": seeds, "costs": costs,
        "variations": pd.DataFrame(variations, columns=["variation", "log_growth"]), "luck": luck, "frozen": frozen,
        "periods": by_period(study, evidence, folds), "removal": removal, "verdicts": verdicts,
        "forecasts": pd.DataFrame(forecasts, columns=["comparison", "t"]),
    }  # fmt: skip
    for name in ("costs", "variations", "luck", "periods", "removal", "verdicts", "forecasts"):
        parts[name].to_csv(ctx.outputs / f"{name}.csv", index=False)
    spells.to_csv(ctx.outputs / "btc_holding_periods.csv", index=False)
    trainings = [{"name": list(map(str, n)), "log_growth": runner.store.get(j)["metrics"]["log_growth"]} for n, j in runner.jobs.items()]
    content = {"gate": gate, "seeds": seeds, "overfitting_by_fold": overfitting, "reality_check_by_fold": reality, "trainings": trainings}
    (ctx.outputs / "results.json").write_text(json.dumps(content, indent=1, default=float) + "\n", encoding="utf-8")
    draw(ctx, removal, {m: list(v.values()) for m, v in seeds.items()}, main_model, evidence.benchmark("fixed_50_50"))
    write_report(ctx, gate, parts)
    return {"gate": gate}
