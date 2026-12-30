"""Phase 05 contract: src.targets.labels.relative_forward_return."""

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.phase(5)


def test_hand_computed_label_sign_and_alignment():
    from src.targets.labels import relative_forward_return

    btc = pd.Series([100.0, 100.0, 105.0, 120.0, 120.0])
    xrp = pd.Series([1.0, 2.0, 2.0, 2.0, 1.0])
    y = relative_forward_return(btc, xrp, horizon=2, delay=1)
    # Decision at t=0 trades at t=1 and is evaluated at t=3: BTC +20%, XRP flat.
    assert y.iloc[0] == pytest.approx(np.log(1.2))
    # Decision at t=1: BTC 105 -> 120, XRP halves.
    assert y.iloc[1] == pytest.approx(np.log(120 / 105) + np.log(2))
    # The last horizon + delay rows have no complete future and must stay missing.
    assert y.iloc[2:].isna().all()
