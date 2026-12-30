# Research objectives

**Primary question:** does switching between BTC and XRP increase an XRP balance after costs, on data
that played no part in designing the strategy?

- Start: 10,000 XRP and 0 BTC. Goal: `Final_XRP_Balance / 10,000 - 1`.
- While holding BTC, wealth is valued as `BTC * BTC_USDT / XRP_USDT`. This is a valuation, not an XRP
  holding. Reports also show the amount left after paying to convert back.
- Allowed positions: BTC and XRP. No leverage, shorting or derivatives trading.

## Goal and selection score are different

Final XRP is the goal and the headline result. It is one number from one price path, so choosing models
by it would reward luck. Candidates are chosen by median log XRP growth across folds, reduced for
drawdown and for unstable results.

## Benchmarks

| Benchmark | What it reveals |
|---|---|
| Hold 10,000 XRP | Whether anything was gained; exactly 0% |
| Hold BTC, after initial cost | Whether the gain is just BTC outperforming XRP |
| 50/50, rebalanced monthly | Whether simple diversification does as well |
| Momentum and moving-average rules | Whether machine learning is needed |
| Random timing, same trades and time in BTC | Whether the timing itself has skill |

A strong claim requires beating both hold benchmarks, judged with risk and uncertainty.

## Notes on measuring in XRP

- Holding XRP has zero volatility in XRP, so its Sharpe ratio is undefined, not zero.
- Holding BTC is the risky position: XRP is lost when XRP rises faster than BTC.
- A strategy can gain XRP while losing dollars. Dollar results are reported alongside.

## Out of scope

Live trading, investment advice, and claims about other assets.
