"""Phase 05 contract: src.validation.splits.walk_forward yields (train, validation) positions."""

import pytest

pytestmark = pytest.mark.phase(5)


@pytest.mark.parametrize("scheme", ["expanding", "rolling"])
def test_folds_are_chronological_and_labels_do_not_overlap(scheme):
    from src.validation.splits import walk_forward

    span, embargo = 25, 72
    folds = list(
        walk_forward(5000, n_folds=4, scheme=scheme, rolling_train=1500, label_span=span, embargo=embargo)
    )
    assert len(folds) == 4
    previous_end = -1
    for train, validation in folds:
        assert max(train) + span + embargo < min(validation)
        assert min(validation) > previous_end
        previous_end = max(validation)
        if scheme == "rolling":
            assert len(train) <= 1500


def test_inner_folds_stay_inside_the_outer_training_window():
    from src.validation.splits import nested_walk_forward

    span, embargo = 25, 72
    folds = list(
        nested_walk_forward(20000, outer_folds=3, inner_folds=2, min_train=8000, label_span=span, embargo=embargo)
    )
    assert len(folds) == 3
    for train, validation, inner in folds:
        assert max(train) + span + embargo < min(validation)
        assert len(inner) == 2
        for inner_train, inner_validation in inner:
            assert set(inner_train) | set(inner_validation) <= set(train)
            assert max(inner_train) + span + embargo < min(inner_validation)
