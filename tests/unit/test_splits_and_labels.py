import numpy as np
import pandas as pd
import pytest

from src.targets.labels import relative_forward_return
from src.validation.splits import nested_walk_forward, walk_forward


def test_validation_blocks_cover_everything_after_the_first_window():
    folds = list(walk_forward(1003, n_folds=4, min_train=300, label_span=9, embargo=10))
    rows = [i for _, v in folds for i in v]
    assert rows == list(range(300, 1003))
    assert folds[0][0] == range(0, 281)


def test_rolling_windows_have_the_requested_length():
    folds = list(walk_forward(1000, n_folds=3, scheme="rolling", rolling_train=200, label_span=1, embargo=1))
    assert {len(t) for t, _ in folds} == {200}


@pytest.mark.parametrize("scheme", ["expanding", "rolling"])
def test_no_training_label_reaches_any_validation_block(scheme):
    span = 25
    folds = nested_walk_forward(
        30000, outer_folds=6, inner_folds=3, min_train=9000, label_span=span, embargo=72, scheme=scheme
    )
    for train, validation, inner in folds:
        assert train[-1] + span < validation[0]
        for inner_train, inner_validation in inner:
            assert inner_train[-1] + span < inner_validation[0]
            assert inner_validation[-1] + span < validation[0]


def test_bad_requests_are_refused():
    with pytest.raises(ValueError, match="empty"):
        list(walk_forward(100, n_folds=2, label_span=25, embargo=72))
    with pytest.raises(ValueError, match="scheme"):
        list(walk_forward(100, n_folds=2, label_span=1, embargo=1, scheme="random"))


def test_a_missing_price_removes_only_the_labels_that_need_it():
    price = pd.Series(np.arange(1.0, 21.0))
    price[10] = np.nan
    y = relative_forward_return(price, pd.Series(1.0, index=price.index), horizon=4, delay=1)
    assert sorted(y.index[y.isna()]) == [5, 9, 15, 16, 17, 18, 19]
