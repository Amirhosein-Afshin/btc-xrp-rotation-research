# Target definition

With horizon `H`, execution delay `d = 1` and bar-open prices:

    R[t] = log(BTC[t+d+H] / BTC[t+d]) - log(XRP[t+d+H] / XRP[t+d])

Positive `R` means BTC outperforms, so holding BTC gains XRP. The label starts at the open where the
trade could happen, not at the close used to decide.

## Main output: expected return

Models predict `R` itself. The trading rule compares the forecast with the hurdle:

    hurdle_buy  = cost_multiple * one_way_cost + buy_margin
    hurdle_sell = cost_multiple * one_way_cost + sell_margin

| Holding | Switch if | Otherwise |
|---|---|---|
| XRP | forecast > hurdle_buy | keep XRP |
| BTC | forecast < -hurdle_sell | keep BTC |

The space between the two hurdles prevents repeated switching around one level. The margins may differ
by direction, which keeps the idea of separate BUY and SELL thresholds.

Return forecasts are usually much smaller than actual returns, so a well-calibrated model may rarely
clear the hurdle. Few trades would then be a finding, not a fault to be tuned away.

## Comparison output: direction

A classifier predicts whether `R > 0`; exact ties count as 0. It is reported for calibration and
classification metrics and is not used to trade. A probability of 73% says nothing about whether the
expected move covers the cost.

The three-class BUY / SELL / NEUTRAL target from the brief is replaced by the hurdle, which does the
same job without discarding or relabelling small moves.

## Rules

- The last `H + d` rows have no complete outcome. They stay missing and are not used.
- Labels at neighbouring hours share most of their outcome window. The effective sample is roughly the
  number of rows divided by `H`.
