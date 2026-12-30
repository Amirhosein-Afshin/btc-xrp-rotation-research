"""Describe features without looking at any future return."""

from __future__ import annotations

import numpy as np
import pandas as pd


def redundant_pairs(correlation: pd.DataFrame, threshold: float) -> pd.DataFrame:
    upper = correlation.where(np.triu(np.ones(correlation.shape, dtype=bool), k=1))
    pairs = upper.stack().rename("correlation").rename_axis(["feature_a", "feature_b"]).reset_index()
    pairs = pairs[pairs["correlation"].abs() >= threshold]
    return pairs.sort_values("correlation", key=abs, ascending=False, ignore_index=True)


def effective_dimensions(correlation: pd.DataFrame) -> float:
    """Participation ratio of the eigenvalues: n for independent columns, 1 for identical ones."""
    eigenvalues = np.linalg.eigvalsh(correlation.to_numpy())
    return float(eigenvalues.sum() ** 2 / (eigenvalues**2).sum())


def variance_inflation(correlation: pd.DataFrame) -> pd.Series:
    return pd.Series(np.diag(np.linalg.inv(correlation.to_numpy())), index=correlation.index)


def yearly_shift(features: pd.DataFrame) -> pd.DataFrame:
    """Yearly median, in units of the whole period's interquartile range around its median."""
    spread = features.quantile(0.75) - features.quantile(0.25)
    return (features.groupby(features.index.year).median() - features.median()) / spread
