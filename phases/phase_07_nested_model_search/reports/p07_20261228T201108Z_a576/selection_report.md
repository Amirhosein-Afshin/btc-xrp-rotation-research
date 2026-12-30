# Trials and choices

110 parameter sets were tried on three inner folds of each outer fold: linear 20, lightgbm 60, tcn 30.
Failed evaluations: 0. The full history is in `outputs/p07_20261228T201108Z_a576/trial_history.csv`.

Parameter sets that met the drawdown and trade-count limits, summed over the six outer folds: linear 17, lightgbm 54, tcn 18.

## Chosen on inner folds

| outer | model | trial | score | feasible | cost multiple | buy margin bps | sell margin bps | min holding bars |
|---|---|---|---|---|---|---|---|---|
| 1 | linear | 3 | -0.047 | yes | 1.5 | 9 | 36 | 48 |
| 1 | lightgbm | 32 | +0.137 | yes | 3.0 | 39 | 8 | 0 |
| 1 | tcn | 4 | +0.008 | yes | 2.0 | 36 | 17 | 0 |
| 2 | linear | 5 | -0.254 | no | 2.0 | 29 | 16 | 48 |
| 2 | lightgbm | 47 | +0.000 | no | 3.0 | 35 | 24 | 24 |
| 2 | tcn | 14 | -0.074 | no | 1.0 | 3 | 10 | 24 |
| 3 | linear | 1 | -0.498 | no | 3.0 | 43 | 29 | 12 |
| 3 | lightgbm | 58 | -0.098 | no | 2.0 | 15 | 39 | 48 |
| 3 | tcn | 10 | -0.266 | no | 3.0 | 41 | 20 | 0 |
| 4 | linear | 1 | -0.645 | no | 3.0 | 43 | 29 | 12 |
| 4 | lightgbm | 27 | -0.562 | yes | 3.0 | 49 | 22 | 12 |
| 4 | tcn | 23 | -0.174 | no | 3.0 | 32 | 49 | 48 |
| 5 | linear | 0 | -0.500 | no | 1.0 | 43 | 5 | 24 |
| 5 | lightgbm | 31 | -0.178 | no | 2.0 | 33 | 13 | 48 |
| 5 | tcn | 3 | -0.508 | no | 1.0 | 45 | 13 | 12 |
| 6 | linear | 19 | +0.175 | yes | 2.0 | 3 | 11 | 48 |
| 6 | lightgbm | 31 | +0.317 | yes | 2.0 | 33 | 13 | 48 |
| 6 | tcn | 9 | +0.222 | yes | 3.0 | 12 | 6 | 24 |

`Feasible: no` means that no parameter set met the limits, and the best score was used instead.
