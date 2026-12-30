"""Phase 04 contract: deleting the future must not change any past feature value."""

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.phase(4)


def toy_bars(n=1500):
    """Random numbers used only to exercise code; never a research input."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2020-01-01", periods=n, freq="1h", tz="UTC")
    data = {}
    for asset, price in (("btc", 100.0), ("xrp", 1.0), ("eth", 10.0)):
        close = price * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        data |= {
            f"{asset}_open": close,
            f"{asset}_high": close * 1.01,
            f"{asset}_low": close * 0.99,
            f"{asset}_close": close,
            f"{asset}_volume": rng.lognormal(size=n),
        }
        data[f"{asset}_taker_buy_volume"] = data[f"{asset}_volume"] * rng.uniform(size=n)
    return pd.DataFrame(data, index=index)


@pytest.mark.parametrize("cut", [900, 1200])
def test_features_do_not_use_the_future(cut):
    from src.features.engine import compute_features

    bars = toy_bars()
    full = compute_features(bars).iloc[:cut]
    truncated = compute_features(bars.iloc[:cut])
    pd.testing.assert_frame_equal(full, truncated)
