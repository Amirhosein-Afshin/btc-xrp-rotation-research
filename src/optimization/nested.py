"""Train one parameter set on one window and trade it on the next. No PyTorch import at the top."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.load import load_partition
from src.evaluation.metrics import performance
from src.features.engine import column_specs, full_history_columns
from src.models.checkpoint import atomic_write
from src.models.inputs import InputPreparer, TrainingSet, usable_rows
from src.models.tabular import build_model
from src.portfolio.decision import hurdle_bps
from src.portfolio.follow import backtest
from src.portfolio.simulator import Venue, venue_from_market
from src.portfolio.state import random_positions, state_path
from src.utils.config import label_span_bars, load_all, one_way_rotation_cost_bps

PHASE = 7


@dataclass(frozen=True)
class Study:
    """Everything a trial needs, for the whole development period."""

    cfg: dict
    features: pd.DataFrame
    labels: pd.DataFrame
    venue: Venue
    states: np.ndarray
    required: list[str]
    late: list[str]


@lru_cache(maxsize=1)
def load_study(root: Path, states_file: Path) -> Study:
    cfg = load_all(root)
    features = load_partition("features", "development", PHASE, root)
    market = load_partition("market_1h", "development", PHASE, root)
    market = market[market["open_time"] >= features["open_time"].iloc[0]].reset_index(drop=True)
    labels = load_partition("labels", "development", PHASE, root)
    if not (market["open_time"].equals(features["open_time"]) and labels["open_time"].equals(features["open_time"])):
        raise RuntimeError("Tables are not aligned")
    venue = venue_from_market(market, cfg)
    if not states_file.exists():
        settings = cfg["feature"]["portfolio_state"]
        rng = np.random.default_rng(cfg["project"]["reproducibility"]["global_seed"])
        paths = [random_positions(venue, settings, rng) for _ in range(settings["training_paths"])]
        states = np.stack([state_path(venue, p, settings).to_numpy() for p in paths])
        atomic_write(states_file, lambda handle: np.save(handle, states))
    required = full_history_columns(cfg)
    columns = list(column_specs(cfg["feature"]))
    return Study(
        cfg, features[columns], labels, venue, np.load(states_file), required, [c for c in columns if c not in required]
    )


@dataclass(frozen=True)
class Prepared:
    data: TrainingSet
    preparer: InputPreparer
    decidable: np.ndarray  # rows with every input that must be present


def prepare(study: Study, train: range, horizon: int) -> Prepared:
    target = study.labels[f"target_{horizon}h"]
    rows = usable_rows(train, study.features, target, study.required)
    preparer = InputPreparer(
        study.late, study.cfg["feature"]["late_history"]["min_training_coverage"], study.cfg["model"]["inputs"]["clip"]
    ).fit(study.features, rows, study.states)
    data = TrainingSet(
        preparer.transform(study.features), preparer.transform_state(study.states), target.to_numpy(),
        rows, label_span_bars(study.cfg["backtest"], horizon),
    )  # fmt: skip
    decidable = study.features[study.required].notna().all(axis=1).to_numpy()
    return Prepared(data, preparer, decidable)


def fit(study: Study, prepared: Prepared, trial: dict, seed: int, checkpoint: Path | None = None) -> Any:
    model = build_model(trial["model"], trial["parameters"], study.cfg["model"]["neural_training"], seed)
    return model.fit(prepared.data, checkpoint) if trial["model"] == "tcn" else model.fit(prepared.data)


def forecaster(prepared: Prepared, model: Any, window: range):
    """Forecast at bar t of the window, given the portfolio state at that moment."""
    rows = np.arange(window.start, window.stop)
    encoded, usable = model.encode(prepared.data.inputs, rows), prepared.decidable[rows]

    def forecast(t: int, state: tuple[float, ...]) -> float:
        if not usable[t]:
            return float("nan")
        return model.forecast(encoded[t], prepared.preparer.transform_state(state))

    return forecast


def trade(study: Study, forecast: Any, strategy: dict, window: range) -> dict[str, Any]:
    """Backtest on a window. Returns metrics, daily growth and the forecasts on the path that was followed."""
    cfg, venue = study.cfg, study.venue.between(window.start, window.stop)
    cost = one_way_rotation_cost_bps(cfg["backtest"])
    settings = cfg["feature"]["portfolio_state"]
    result = backtest(
        venue, forecast, settings,
        hurdle_bps(cost, strategy["cost_multiple"], strategy["buy_margin_bps"]),
        hurdle_bps(cost, strategy["cost_multiple"], strategy["sell_margin_bps"]),
        cfg["project"]["capital"]["initial_xrp"], strategy["min_holding_bars"],
    )  # fmt: skip
    usd = float(pd.Series(venue.xrp_close).dropna().iloc[-1])
    metrics = performance(result, usd, cfg["project"]["research"]["annualization_days"])
    daily = np.log(result.equity.resample("1D").last() / cfg["project"]["capital"]["initial_xrp"])
    states = state_path(venue, (result.in_btc > 0.5).to_numpy(), settings).to_numpy()
    path = np.array([forecast(t, tuple(s)) for t, s in enumerate(states)])
    return {"metrics": metrics, "daily_growth": np.diff(daily, prepend=0.0), "forecasts": path, "result": result}


def run_trial(root: Path, states_file: Path, trial: dict, train: range, window: range, horizon: int, seed: int,
              checkpoint: Path | None = None) -> dict[str, Any]:  # fmt: skip
    """One inner-fold evaluation, as plain values that can be stored."""
    study = load_study(root, states_file)
    prepared = prepare(study, train, horizon)
    model = fit(study, prepared, trial, seed, checkpoint)
    outcome = trade(study, forecaster(prepared, model, window), trial["strategy"], window)
    return {
        "metrics": outcome["metrics"],
        "daily_growth": [round(float(g), 6) for g in outcome["daily_growth"]],
        "forecasts": [None if np.isnan(f) else round(float(f), 7) for f in outcome["forecasts"]],
        "epochs": getattr(model, "best_epoch", None),
    }


class Encoded:
    """A trained network reduced to arrays, so that it can be averaged with LightGBM without PyTorch."""

    def __init__(self, path: Path) -> None:
        with np.load(path) as f:
            self.encoded, self.scale = f["encoded"], float(f["scale"])
            self.head = [f[f"head_{i}"] for i in range(4)]

    @staticmethod
    def save(path: Path, model: Any, prepared: Prepared, window: range) -> None:
        encoded = model.encode(prepared.data.inputs, np.arange(window.start, window.stop))
        head = {f"head_{i}": a for i, a in enumerate(model._head)}
        atomic_write(path, lambda handle: np.savez(handle, encoded=encoded, scale=model.target_scale, **head))

    def forecast(self, t: int, state: np.ndarray) -> float:
        weights, _, output, bias = self.head
        hidden = np.maximum(self.encoded[t] + state @ weights[-len(state) :], 0)
        return float((hidden @ output + bias[0]) * self.scale)


def run_outer(root: Path, states_file: Path, trial: dict, train: range, window: range, horizon: int, seed: int,
              checkpoint: Path | None = None, network: Path | None = None, average_with: Path | None = None) -> dict[str, Any]:  # fmt: skip
    """Refit the chosen trial on the outer training window and trade the outer validation block.

    `network` saves the trained network as arrays; `average_with` reads them for an equal-weight average.
    """
    study = load_study(root, states_file)
    prepared = prepare(study, train, horizon)
    model = fit(study, prepared, trial, seed, checkpoint)
    if network:
        Encoded.save(network, model, prepared, window)
    forecast = forecaster(prepared, model, window)
    if average_with:
        single, other = forecast, Encoded(average_with)

        def forecast(t: int, state: tuple[float, ...]) -> float:
            return (single(t, state) + other.forecast(t, prepared.preparer.transform_state(state))) / 2

    outcome = trade(study, forecast, trial["strategy"], window)
    result = outcome["result"]
    return {
        "metrics": outcome["metrics"],
        "daily_growth": [float(g) for g in outcome["daily_growth"]],
        "forecasts": [None if np.isnan(f) else float(f) for f in outcome["forecasts"]],
        "training_mean": float(prepared.data.target[prepared.data.rows].mean()),
        "trades": result.trades.assign(executed_at=result.trades["executed_at"].astype(str))[
            ["executed_at", "to", "wealth_before_xrp", "cost_xrp"]
        ].to_dict("records"),
        "neutral_columns": prepared.preparer.unused,
        "epochs": getattr(model, "best_epoch", None),
    }
