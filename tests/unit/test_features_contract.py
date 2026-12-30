"""Phase 04 contract: src.features.engine.compute_features(bars) -> DataFrame.

bars is indexed by UTC bar-open time with columns btc_close, xrp_close, and so on.
"""

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.phase(4)


def test_relative_return_is_btc_minus_xrp():
    from src.features.relative import relative_return

    btc, xrp = pd.Series([100.0, 110.0]), pd.Series([1.0, 1.05])
    result = relative_return(btc, xrp)
    assert np.isnan(result.iloc[0])
    assert result.iloc[1] == pytest.approx(np.log(1.10) - np.log(1.05))
