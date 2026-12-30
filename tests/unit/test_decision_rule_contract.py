"""Phase 05 contract: src.portfolio.decision.decide(holding, forecast_bps, buy_hurdle_bps, sell_hurdle_bps).

forecast_bps is the expected BTC-minus-XRP return. A hurdle already contains cost and margin.
"""

import pytest

pytestmark = pytest.mark.phase(5)


@pytest.mark.parametrize(
    ("holding", "forecast", "expected"),
    [
        ("XRP", 38, "BUY"),
        ("XRP", 37, "NEUTRAL"),  # exactly at the hurdle is not enough
        ("XRP", -500, "NEUTRAL"),  # already in the favoured asset
        ("BTC", -48, "SELL"),
        ("BTC", -47, "NEUTRAL"),
        ("BTC", 20, "NEUTRAL"),
    ],
)
def test_trade_only_when_forecast_exceeds_the_hurdle(holding, forecast, expected):
    from src.portfolio.decision import decide

    assert decide(holding, forecast, buy_hurdle_bps=37, sell_hurdle_bps=47) == expected
