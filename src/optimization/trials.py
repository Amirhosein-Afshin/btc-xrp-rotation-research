"""The complete list of parameter sets, drawn before any model is trained."""

from __future__ import annotations

from typing import Any

import optuna

STRATEGY = "strategy"


def _draw(trial: optuna.Trial, space: dict[str, dict[str, Any]], prefix: str) -> dict[str, Any]:
    values = {}
    for name, spec in space.items():
        key = f"{prefix}.{name}"
        if spec["type"] == "choice":
            values[name] = trial.suggest_categorical(key, spec["values"])
        else:
            values[name] = trial.suggest_float(key, spec["low"], spec["high"], log=spec["type"] == "log_uniform")
    return values


def planned_trials(optimization: dict[str, Any], model: str, seed: int) -> list[dict[str, Any]]:
    """Random search does not learn from results, so every trial can be fixed in advance."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    plan = []
    for number in range(optimization["search"]["trials"][model]):
        trial = study.ask()
        plan.append(
            {
                "model": model, "trial": number,
                "parameters": _draw(trial, optimization["spaces"][model], model),
                "strategy": _draw(trial, optimization["spaces"][STRATEGY], STRATEGY),
            }
        )  # fmt: skip
        study.tell(trial, 0.0)
    return plan
