# Phase 07 report: neural network and comparison models

## Actual observations

- 110 parameter sets were evaluated, as planned before the first one was trained. 0 evaluations failed.
- Choices were made on inner folds only. The results below come from outer folds that played no part in them.

## Calculated metrics

### Six outer folds, after costs

| method | median growth | summed growth | positive folds | worst drawdown | trades | time in btc | score | feasible |
|---|---|---|---|---|---|---|---|---|
| linear | +0.000 | -2.28 | 2 | 80% | 28 | 44% | -0.692 | no |
| lightgbm | +0.095 | +0.56 | 3 | 65% | 90 | 49% | -0.427 | no |
| tcn | -0.130 | -1.54 | 1 | 80% | 40 | 46% | -0.831 | no |
| average | -0.191 | -0.83 | 2 | 75% | 58 | 47% | -0.773 | no |
| linear_8h | +0.000 | -0.24 | 2 | 73% | 20 | 38% | -0.542 | no |
| lightgbm_8h | +0.000 | -0.22 | 2 | 56% | 24 | 17% | -0.366 | no |
| tcn_8h | +0.000 | +0.17 | 2 | 74% | 38 | 26% | -0.586 | no |
| hold_xrp | +0.000 | +0.00 | 0 | 0% | 0 | 0% | +0.000 | no |
| hold_btc | -0.100 | -0.37 | 3 | 80% | 12 | 100% | -0.932 | no |
| fixed_50_50 | -0.009 | +0.65 | 3 | 48% | 65 | 50% | -0.486 | yes |

Growth is the logarithm of final over initial XRP, so 0 equals holding XRP. Names ending in `h` use another horizon with the
same settings. `Score` is the selection score from the configuration.

### Log growth by fold

| fold | average | fixed 50 50 | hold btc | lightgbm | linear | tcn |
|---|---|---|---|---|---|---|
| 1 | +0.56 | +0.89 | +0.96 | +0.67 | +0.10 | +0.68 |
| 2 | -0.50 | -0.23 | -0.80 | -0.11 | -1.09 | -0.74 |
| 3 | -0.38 | -0.11 | -0.28 | -0.45 | +0.00 | -0.26 |
| 4 | +0.00 | +0.09 | +0.08 | +0.30 | +0.00 | +0.00 |
| 5 | +0.14 | +0.52 | +1.01 | +0.41 | +0.00 | +0.00 |
| 6 | -0.66 | -0.51 | -1.35 | -0.26 | -1.30 | -1.22 |

### Forecast quality

| model | squared error gain | low | high | median rank correlation | folds with positive correlation | brier | brier of constant |
|---|---|---|---|---|---|---|---|
| linear | -1.0030 | -1.8637 | -0.3637 | -0.047 | 2 | 0.2462 | 0.2465 |
| lightgbm | -0.7185 | -1.2687 | -0.2676 | -0.003 | 2 | 0.2465 | 0.2465 |
| tcn | -0.8607 | -1.4977 | -0.3422 | +0.033 | 4 | 0.2475 | 0.2465 |
| average | -0.5012 | -1.0338 | -0.0802 | +0.046 | 4 | - | - |

`Squared error gain` is the improvement over forecasting the training average, in units of 0.0001, with a 95% interval.
Positive is better. Brier scores rate the probability that BTC wins, and lower is better.

## Assumptions

- Base costs of 27 bps per rotation through USDT.
- Probabilities are calibrated from each model's own inner-fold forecasts instead of separate classifiers.

## Hypotheses

**H1, relative momentum predicts relative returns.** Gain in squared error over a constant: +0.0719 x 0.0001, 95% interval
-0.1051 to +0.2630 with 168-hour blocks, better in 4 of 6 folds. The interval is above zero for every
block length: no. The verdict follows in Phase 08 after correction for ten hypotheses.

## Unavailable information

- Whether the result is robust. Seeds, higher costs and removal of input groups are tested in Phase 08.

## Limitations and unresolved issues

- **Candidate for Phase 08: LightGBM**, the best score on outer folds, although it breaks a selection limit. Choosing the best of four
  methods on these folds makes its result look better than it is.
- Each outer fold may choose different parameters, so this judges the procedure and not one fixed model.
- Folds start with 10,000 XRP each. The joined curve is a display, not one continuous account.

## Reproduction

```bash
python run_phase.py --phase 7 --approved-by NAME --approval-note "WHAT WAS APPROVED" --override-gate "REASON"
```

Finished trials are read from `checkpoints/`. Move that folder away to train everything again.
