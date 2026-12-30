"""Shared by model tests. Must not import PyTorch: LightGBM runs from here in its own process."""

import numpy as np

from src.models.inputs import TrainingSet
from src.models.tabular import build_model


def toy(n=1500):
    """The target follows the first input, plus an effect of the first state input."""
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(n, 5)).astype(np.float32)
    states = rng.normal(size=(3, n, 4)).astype(np.float32)
    target = 0.02 * inputs[:, 0] + rng.normal(0, 0.005, n)
    return TrainingSet(inputs, states, target, np.arange(20, n - 200), label_span=5)


def fit_and_compare(name, parameters, training):
    """Forecasts from the batch form and from the bar-by-bar form, with the true values."""
    data = toy()
    model = build_model(name, parameters, training, seed=1).fit(data)
    rows = np.arange(1320, 1500)
    states = data.states[0, rows]
    batch = model.predict(data.inputs, rows, states)
    encoded = model.encode(data.inputs, rows)
    single = np.array([model.forecast(encoded[i], states[i]) for i in range(40)])
    return batch, single, data.target[rows]
