# Phase 08 report: robustness and Gate 2

**Gate 2: failed.** 5 of 8 criteria met; not met: beats fixed_50_50, growth without the 5 best trades, probability of overfitting. Nothing was frozen, and the final test stays locked. The plan is to report the negative result in Phase 10.

## Actual observations

- 426 models were retrained with settings chosen in Phase 07. No setting was tuned here.
- The candidate is LightGBM, from run `p07_20261228T201108Z_a576`.

## Calculated metrics

### Gate 2

| criterion | value | required | met |
|---|---|---|---|
| beats hold_xrp | 0.557 | above +0.00 | yes |
| beats hold_btc | 0.557 | above -0.37 | yes |
| beats fixed_50_50 | 0.557 | above +0.65 | no |
| growth at 1.5 times the costs | 0.435 | above 0 | yes |
| growth without the 5 best trades | -0.986 | above 0 | no |
| seeds with positive growth, of 5 | 5 | at least 4 | yes |
| probability of overfitting | 0.478 | at most 0.3 | no |
| trades | 90 | at least 30 | yes |

Growth is log XRP growth summed over the six outer folds, so 0 equals holding XRP.

### Seeds

| model | seed 11 | seed 23 | seed 37 | seed 53 | seed 71 |
|---|---|---|---|---|---|
| Neural network (TCN) | -0.45 | -0.65 | -0.08 | -1.17 | -0.08 |
| LightGBM | +0.31 | +0.15 | +0.37 | +0.86 | +0.67 |

### Trading costs

The same trades at higher costs, for each route.

| multiplier | via usdt | direct |
|---|---|---|
| 1.0 | +0.56 | +0.66 |
| 1.5 | +0.44 | +0.59 |
| 2.0 | +0.31 | +0.52 |
| 3.0 | +0.07 | +0.38 |

### Other variations

| variation | log growth |
|---|---|
| Phase 07 settings | +0.56 |
| All settings 10% lower | +2.04 |
| All settings 10% higher | +0.70 |
| Number 1 on inner folds | +0.56 |
| Number 2 on inner folds | -0.60 |
| Number 3 on inner folds | -0.36 |
| Number 4 on inner folds | -0.74 |
| Number 5 on inner folds | +0.21 |
| Untuned trading rule, mean of five seeds | -1.06 |
| Training on the last two years only | -0.14 |

### By year and market condition

| period | days | log growth |
|---|---|---|
| 2020 | 215 | +0.31 |
| 2021 | 366 | +0.25 |
| 2022 | 366 | -0.44 |
| 2023 | 366 | +0.38 |
| 2024 | 367 | -0.18 |
| 2025 | 78 | +0.25 |
| BTC volatility above median | 796 | +0.39 |
| BTC volatility below median | 962 | +0.17 |
| BTC above its trend | 1138 | +0.72 |
| BTC below its trend | 620 | -0.16 |

### Value of each input group

Growth per fold lost by removing the group, with a 95% interval. Positive means that the group helped.

| group | value per fold | low | high | p | tcn value per fold | tcn p |
|---|---|---|---|---|---|---|
| Price and momentum | -0.007 | -0.239 | +0.224 | 0.96 | -0.341 | 0.02 |
| Risk and volatility | -0.087 | -0.275 | +0.077 | 0.32 | -0.321 | 0.01 |
| Relations | +0.107 | -0.141 | +0.360 | 0.39 | +0.093 | 0.42 |
| Order flow and volume | -0.075 | -0.214 | +0.037 | 0.34 | -0.106 | 0.33 |
| Derivatives | +0.041 | -0.083 | +0.184 | 0.57 | -0.387 | 0.00 |
| Market regime | +0.092 | -0.178 | +0.355 | 0.53 | -0.092 | 0.41 |
| Portfolio state | +0.009 | -0.070 | +0.097 | 0.86 | -0.108 | 0.33 |
| On-chain columns only | +0.139 | -0.100 | +0.362 | 0.23 | -0.153 | 0.16 |

LightGBM uses five seeds, the other model one.

### Luck and overfitting

| measure | value |
|---|---|
| Percentile against random timing | 79 |
| Probability of overfitting, mean of six folds | 0.478 |
| Reality Check p-value, median of six folds | 0.48 |
| Deflated Sharpe probability, 110 trials | 0.0226 |
| p-value of growth above holding XRP | 0.731 |

### Forecast comparison

| comparison | t |
|---|---|
| Linear against a constant | -0.81 |
| LightGBM against a constant | -0.25 |
| Neural network (TCN) against a constant | -0.41 |
| Average against a constant | -0.35 |
| TCN against LightGBM | -0.58 |

t is robust to autocorrelation. Against the constant it includes the Clark-West adjustment. Positive favours the first.

## Assumptions

- The Gate 2 definitions were written after Phase 07 was seen, but before this phase computed anything.
- Seeds change the model and the order of training, not the market period.

## Hypotheses

Provisional verdicts on development data. p-values are corrected for ten tests.

| id | effect | low | high | unit | p | p holm | verdict |
|---|---|---|---|---|---|---|---|
| H1 | +0.072 | -0.109 | +0.273 | squared error x 10,000 | 0.480 | 1.000 | inconclusive |
| H2 | -0.075 | -0.214 | +0.037 | log growth per fold | 0.341 | 1.000 | inconclusive |
| H3 | +0.041 | -0.083 | +0.184 | log growth per fold | 0.567 | 1.000 | inconclusive |
| H4 | -0.348 | -1.495 | +0.650 | squared error x 10,000 | 0.575 | 1.000 | inconclusive |
| H5 | -0.232 | -0.559 | +0.075 | log growth per fold | 0.298 | 1.000 | inconclusive |
| H6 | +0.256 | -0.031 | +0.541 | log growth per fold | 0.085 | 0.845 | inconclusive |
| H7 | +0.459 | +0.104 | +0.824 | log growth per fold | 0.084 | 0.845 | not supported |
| H8 | +0.139 | -0.100 | +0.362 | log growth per fold | 0.232 | 1.000 | inconclusive |
| H9 | +0.092 | -0.178 | +0.355 | log growth per fold | 0.526 | 1.000 | inconclusive |
| H10 | +0.009 | -0.070 | +0.097 | log growth per fold | 0.860 | 1.000 | inconclusive |

`Inconclusive` does not mean that there is no effect.

## Unavailable information

- Performance in the test period. It was not read.

## Limitations and unresolved issues

- Six folds and few trades give wide intervals, so only large effects can be found.
- The candidate was chosen on the same outer folds that are used here, which favours it.
- Phase 01, the literature review, has not been done. Its evidence is not part of the verdicts.

## Reproduction

```bash
python run_phase.py --phase 8 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
