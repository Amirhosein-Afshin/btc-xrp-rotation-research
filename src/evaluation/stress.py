"""Variations of a chosen model: other seeds, fewer inputs, moved settings. No PyTorch import at the top."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from src.features.engine import column_specs
from src.optimization.nested import Prepared, fit, forecaster, load_study, prepare, trade

STATE = "portfolio_state"
ONCHAIN = ("btc_mvrv_zscore", "relative_mvrv_zscore", "relative_active_address_growth")


def group_columns(feature_cfg: dict) -> dict[str, list[str]]:
    """Input columns of each group, plus the three on-chain columns as an extra set."""
    specs = column_specs(feature_cfg)
    group = {f["name"]: f["group"] for f in feature_cfg["features"]}
    names = {c: max((n for n in group if c.startswith(n)), key=len) for c in specs}
    sets = {g: [c for c in specs if group[names[c]] == g] for g in feature_cfg["groups"] if g != STATE}
    return sets | {STATE: [], "onchain_columns": [c for c in specs if names[c] in ONCHAIN]}


def without(prepared: Prepared, columns: list[str], state: bool) -> Prepared:
    """Give the columns, or the portfolio state, their neutral value everywhere."""
    preparer, data = prepared.preparer, prepared.data
    inputs = data.inputs.copy()
    inputs[:, [preparer.columns.index(c) for c in columns]] = 0
    flags = [len(preparer.columns) + preparer.late.index(c) for c in columns if c in preparer.late]
    inputs[:, flags] = 0
    if not state:
        return replace(prepared, data=replace(data, inputs=inputs))
    # Dividing by infinity makes every state neutral, during the backtest as well.
    blind = replace(preparer, state_scale=np.full_like(preparer.state_scale, np.inf, dtype=float))
    return Prepared(replace(data, inputs=inputs, states=np.zeros_like(data.states)), blind, prepared.decidable)


def run_variant(root: Path, states_file: Path, trial: dict, train: range, window: range, horizon: int, seed: int,
                removed: str | None = None, checkpoint: Path | None = None) -> dict[str, Any]:  # fmt: skip
    """Train on one outer window, trade the next, and return plain values that can be stored."""
    study = load_study(root, states_file)
    prepared = prepare(study, train, horizon)
    if removed:
        prepared = without(prepared, group_columns(study.cfg["feature"])[removed], removed == STATE)
    model = fit(study, prepared, trial, seed, checkpoint)
    outcome = trade(study, forecaster(prepared, model, window), trial["strategy"], window)
    return {"metrics": outcome["metrics"], "daily_growth": [float(g) for g in outcome["daily_growth"]]}


def moved(trial: dict, factor: float) -> dict:
    """Multiply every numeric setting by a factor, within its natural limits."""

    def move(name: str, value: float) -> float:
        if isinstance(value, int):
            return max(1, round(value * factor)) if value else 0
        return min(1.0, value * factor) if name in ("subsample", "colsample_bytree") else value * factor

    return trial | {part: {k: move(k, v) for k, v in trial[part].items()} for part in ("parameters", "strategy")}
