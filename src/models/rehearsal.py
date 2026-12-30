"""Checks of the training system that must run in a process of their own."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import numpy as np

from src.models.inputs import TrainingSet
from src.models.tabular import build_model


def save_training_set(path: Path, data: TrainingSet) -> None:
    np.savez(path, inputs=data.inputs, states=data.states, target=data.target, rows=data.rows, span=data.label_span)


def load_training_set(path: Path) -> TrainingSet:
    with np.load(path) as f:
        return TrainingSet(f["inputs"], f["states"], f["target"], f["rows"], int(f["span"]))


def train_and_die(data: Path, parameters: dict, training: dict, seed: int, checkpoint: Path, epoch: int) -> None:
    """Train a network and kill this process, without warning, right after the given epoch."""

    def stop(done: int) -> None:
        if done == epoch:
            os.kill(os.getpid(), signal.SIGKILL)

    build_model("tcn", parameters, training, seed).fit(load_training_set(data), checkpoint, stop)


def time_trees(data: Path, parameters: dict, seed: int, steps: int) -> tuple[float, float]:
    """Seconds to train once, and seconds per bar-by-bar forecast."""
    training_set = load_training_set(data)
    begin = time.perf_counter()
    model = build_model("lightgbm", parameters, {}, seed).fit(training_set)
    fitted = time.perf_counter()
    rows = training_set.rows[:steps]
    encoded = model.encode(training_set.inputs, rows)
    states = training_set.states[0, rows]
    for e, s in zip(encoded, states):
        model.forecast(e, s)
    return fitted - begin, (time.perf_counter() - fitted) / len(rows)
