"""One preparation of inputs for every model, fitted on training rows only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class InputPreparer:
    """Robust scaling, neutral values for missing data, and flags for columns that start late.

    `late` lists columns whose source begins after the sample. One that is seen in too few training
    rows is neutral in the whole fold, flag included, because its effect cannot be learned.
    """

    late: list[str]
    min_coverage: float
    clip: float
    columns: list[str] = field(default_factory=list)
    unused: list[str] = field(default_factory=list)
    center: np.ndarray | None = None
    scale: np.ndarray | None = None
    state_center: np.ndarray | None = None
    state_scale: np.ndarray | None = None

    def fit(self, features: pd.DataFrame, rows: np.ndarray, states: np.ndarray) -> InputPreparer:
        """`rows` are training positions; `states` has shape (paths, all rows, state inputs)."""
        self.columns = list(features)
        train = features.iloc[rows]
        self.unused = [c for c in self.late if train[c].notna().mean() < self.min_coverage]
        self.center = train.median().fillna(0).to_numpy()
        self.scale = _nonzero((train.quantile(0.75) - train.quantile(0.25)).to_numpy())
        seen = states[:, rows].reshape(-1, states.shape[-1])
        self.state_center, self.state_scale = seen.mean(axis=0), _nonzero(seen.std(axis=0))
        return self

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        """Scaled columns followed by one availability flag per late column."""
        if list(features) != self.columns:
            raise ValueError("Columns differ from those used in training")
        scaled = np.clip((features.to_numpy(dtype=float) - self.center) / self.scale, -self.clip, self.clip)
        scaled[:, [self.columns.index(c) for c in self.unused]] = np.nan
        flags = ~np.isnan(scaled[:, [self.columns.index(c) for c in self.late]])
        return np.hstack([np.nan_to_num(scaled, nan=0.0), flags]).astype(np.float32)

    def transform_state(self, states: np.ndarray) -> np.ndarray:
        scaled = (np.asarray(states, dtype=float) - self.state_center) / self.state_scale
        return np.clip(scaled, -self.clip, self.clip).astype(np.float32)


def _nonzero(scale: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)


@dataclass(frozen=True)
class TrainingSet:
    """Prepared inputs for all rows of the grid, and the rows that may be learned from."""

    inputs: np.ndarray  # (all rows, inputs)
    states: np.ndarray  # (paths, all rows, state inputs)
    target: np.ndarray  # (all rows,), missing where unusable
    rows: np.ndarray  # training positions, in time order
    label_span: int

    def one_state_per_row(self, rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return self.states[rng.integers(0, len(self.states), len(rows)), rows]


def usable_rows(window: range, features: pd.DataFrame, target: pd.Series, required: list[str]) -> np.ndarray:
    """Positions in the window with a label and every column that must be present."""
    positions = np.arange(window.start, window.stop)
    ok = features[required].notna().all(axis=1).to_numpy() & target.notna().to_numpy()
    return positions[ok[positions]]
