"""Chronological folds. Positions refer to rows of a complete hourly grid."""

from __future__ import annotations

from collections.abc import Iterator

Fold = tuple[range, range]


def walk_forward(
    n: int,
    *,
    n_folds: int,
    label_span: int,
    embargo: int,
    scheme: str = "expanding",
    rolling_train: int | None = None,
    min_train: int | None = None,
) -> Iterator[Fold]:
    """Yield (train, validation). Validation blocks are consecutive and reach the last row.

    A row t uses prices up to t + label_span, so training stops label_span + embargo rows before
    validation begins. Without min_train the data are divided into n_folds + 1 equal blocks.
    """
    if scheme not in ("expanding", "rolling"):
        raise ValueError(f"Unknown scheme {scheme}")
    if scheme == "rolling" and not rolling_train:
        raise ValueError("rolling needs rolling_train")
    first = min_train if min_train is not None else n // (n_folds + 1)
    if n - first < n_folds:
        raise ValueError("Too few rows for this many folds")
    edges = [first + (n - first) * k // n_folds for k in range(n_folds + 1)]
    for start, end in zip(edges, edges[1:]):
        train_end = start - label_span - embargo
        train_start = max(0, train_end - rolling_train) if scheme == "rolling" else 0
        if train_end <= train_start:
            raise ValueError("A training window is empty after purging")
        yield range(train_start, train_end), range(start, end)


def nested_walk_forward(
    n: int,
    *,
    outer_folds: int,
    inner_folds: int,
    min_train: int,
    label_span: int,
    embargo: int,
    scheme: str = "expanding",
    inner_min_train_fraction: float = 0.5,
) -> Iterator[tuple[range, range, list[Fold]]]:
    """Yield (train, validation, inner folds). Inner folds lie inside the outer training window."""
    outer = walk_forward(
        n, n_folds=outer_folds, scheme=scheme, rolling_train=min_train, min_train=min_train,
        label_span=label_span, embargo=embargo,
    )  # fmt: skip
    for train, validation in outer:
        first = int(len(train) * inner_min_train_fraction)
        inner = walk_forward(
            len(train), n_folds=inner_folds, scheme=scheme, rolling_train=first, min_train=first,
            label_span=label_span, embargo=embargo,
        )  # fmt: skip
        yield train, validation, [(train[a.start : a.stop], train[b.start : b.stop]) for a, b in inner]
