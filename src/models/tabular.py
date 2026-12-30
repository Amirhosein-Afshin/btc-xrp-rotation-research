"""Comparison models. They see the current hour of the same inputs, and the same portfolio state.

PyTorch and LightGBM load different OpenMP libraries. On macOS a process that uses both crashes or
hangs, so LightGBM must run in a process of its own (src/models/isolated.py). Both sides check this.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge

from src.models.inputs import TrainingSet


class LinearModel:
    def __init__(self, parameters: dict[str, Any], seed: int) -> None:
        self.p, self.seed = parameters, seed

    def fit(self, data: TrainingSet) -> LinearModel:
        states = data.one_state_per_row(data.rows, np.random.default_rng(self.seed))
        x = np.hstack([data.inputs[data.rows], states]).astype(float)
        model = Ridge(alpha=self.p["alpha"]).fit(x, data.target[data.rows])
        width = data.inputs.shape[1]
        self.weights, self.state_weights, self.bias = model.coef_[:width], model.coef_[width:], model.intercept_
        return self

    def predict(self, inputs: np.ndarray, rows: np.ndarray, states: np.ndarray) -> np.ndarray:
        return self.encode(inputs, rows) + states @ self.state_weights

    def encode(self, inputs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return inputs[rows].astype(float) @ self.weights + self.bias

    def forecast(self, encoded: np.ndarray, state: np.ndarray) -> float:
        return float(encoded + state @ self.state_weights)


class BoostedTrees:
    def __init__(self, parameters: dict[str, Any], seed: int) -> None:
        depth = parameters["max_depth"]
        self.p = parameters | {
            "num_leaves": 2**depth, "subsample_freq": 1, "random_state": seed, "n_jobs": 1,
            "deterministic": True, "force_col_wise": True, "verbose": -1,
        }  # fmt: skip
        self.seed = seed

    def fit(self, data: TrainingSet) -> BoostedTrees:
        if "torch" in sys.modules:
            raise ImportError("LightGBM cannot share a process with PyTorch; use src.models.isolated")
        import lightgbm as lgb

        states = data.one_state_per_row(data.rows, np.random.default_rng(self.seed))
        x = np.hstack([data.inputs[data.rows], states])
        self.booster = lgb.LGBMRegressor(**self.p).fit(x, data.target[data.rows]).booster_
        return self

    def predict(self, inputs: np.ndarray, rows: np.ndarray, states: np.ndarray) -> np.ndarray:
        return self.booster.predict(np.hstack([inputs[rows], states]))

    def encode(self, inputs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return inputs[rows]

    def forecast(self, encoded: np.ndarray, state: np.ndarray) -> float:
        return float(self.booster.predict(np.concatenate([encoded, state])[None], num_threads=1)[0])


def build_model(name: str, parameters: dict[str, Any], training: dict[str, Any], seed: int):
    """Create a model by the name used in the configuration."""
    if name == "linear":
        return LinearModel(parameters, seed)
    if name == "lightgbm":
        return BoostedTrees(parameters, seed)
    if name == "tcn":
        from src.models.tcn import TCNModel

        return TCNModel(parameters, training, seed)
    raise KeyError(name)
