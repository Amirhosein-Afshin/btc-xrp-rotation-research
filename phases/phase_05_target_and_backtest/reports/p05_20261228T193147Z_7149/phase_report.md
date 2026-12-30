# Phase 05 report: target, folds and portfolio engine

## Actual observations

- Labels exist for 59,417 of 59,616 development hours at the 24-hour horizon.
- 58,660 hours have both a label and every column whose source covers the whole sample.
- Six outer folds were fixed; validation runs from 2020-05-31 to 2025-03-19.

## Calculated metrics

### What a forecast must achieve, through USDT

| Horizon | Average move | Hit rate needed |
|---|---|---|
| 8 hours | 1.33% | 60.2% |
| 24 hours | 2.44% | 55.5% |

The most volatile 5% of days contain 25% of all 24-hour movement.

### Holding benchmarks over the six validation blocks, after costs

| benchmark | final xrp | xrp return | max drawdown xrp | rebalances | total costs |
|---|---|---|---|---|---|
| hold_xrp | 10,000 | +0.0% | 0.0% | 0 | 0 |
| hold_btc | 7,253 | -27.5% | 83.1% | 2 | 47 |
| fixed_50_50 | 19,568 | +95.7% | 49.3% | 59 | 196 |

Log growth in XRP per fold, where zero equals holding XRP:

| period | fixed 50 50 | hold btc |
|---|---|---|
| all folds | +0.67 | -0.32 |
| fold 1 | +0.89 | +0.96 |
| fold 2 | -0.23 | -0.80 |
| fold 3 | -0.11 | -0.28 |
| fold 4 | +0.09 | +0.08 |
| fold 5 | +0.52 | +1.01 |
| fold 6 | -0.51 | -1.35 |

### Bookkeeping check with random switches at real prices

| route | trades | orders | largest replay difference | log growth difference from formula | average cost bps |
|---|---|---|---|---|---|
| via_usdt | 570 | 1140 | 0.0e+00 | 2.4e-05 | 27.0 |
| direct | 570 | 570 | 0.0e+00 | 4.0e-05 | 15.5 |

The formula ignores lot rounding, which explains its difference.

### Portfolio-state inputs on random training paths

| input | p01 | p25 | median | p75 | p99 |
|---|---|---|---|---|---|
| holding_btc | +0.00 | +0.00 | +1.00 | +1.00 | +1.00 |
| time_since_trade | +0.00 | +3.04 | +4.22 | +5.27 | +6.58 |
| gain_since_entry | -0.36 | -0.02 | -0.00 | +0.02 | +0.34 |
| wealth_drawdown | -0.77 | -0.14 | -0.07 | -0.02 | +0.00 |

Their wealth differs from the exact engine by at most 5e-15 in log terms.

## Assumptions

- 27 bps per rotation through USDT, including a fee of 10 bps per order. The fee tier was not confirmed.
- Orders fill completely at the hour's opening price plus spread and slippage.
- Current lot sizes apply to all history.

## Hypotheses

None was tested. The momentum and moving-average rules are implemented, but their results belong to Gate 1.

## Unavailable information

- Historical order books, so slippage in violent hours cannot be measured.
- Historical fee tiers and lot sizes.

## Limitations and unresolved issues

- Neighbouring labels overlap. The validation blocks hold only about 1,754 independent 24-hour windows.
- Each fold starts and ends in XRP, which adds one conversion for strategies that finish in BTC.
- Models learn portfolio state from random position paths. A trained strategy may visit other states more often.
- The route decision is explained in `route_decision.md`; fold dates are in `folds_report.md`.

## Reproduction

```bash
python run_phase.py --phase 5 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
