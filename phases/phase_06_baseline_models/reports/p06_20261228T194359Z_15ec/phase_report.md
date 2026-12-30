# Phase 06 report: simple rules, Gate 1 and training system

**Gate 1: failed.** The runner blocks Phase 07. Neither rule uses a learned model, so this does not show that a model
would fail. Going on is the user's decision and needs a written reason (`--override-gate`).

## Actual observations

- Both rules were run on six outer validation folds after costs, with the 168-hour lookback fixed in advance.
- A network training run was killed after epoch 3 and resumed at epoch 4 on `mps`.

## Calculated metrics

### Gate 1

Required: median growth above 0, at least 4 positive folds, and at least the 90th percentile of random timing.

| rule | median log growth | positive folds | random timing percentile | meets median | meets positive folds | meets random timing | passes |
|---|---|---|---|---|---|---|---|
| momentum_rule | -0.567 | 2 | 88.0 | no | no | no | no |
| moving_average_rule | -0.749 | 1 | 60.7 | no | no | no | no |

### Log growth in XRP per fold

| fold | Momentum | Moving average |
|---|---|---|
| 1 | +0.39 | +0.45 |
| 2 | -0.73 | -0.65 |
| 3 | -0.72 | -1.55 |
| 4 | -0.41 | -0.84 |
| 5 | +0.03 | -0.52 |
| 6 | -1.00 | -1.25 |

### All folds together

| rule | variant | summed log growth | worst drawdown | trades | time in btc | costs in xrp |
|---|---|---|---|---|---|---|
| momentum_rule | base | -2.44 | 66% | 1424 | 60% | 32,709 |
| momentum_rule | no costs | +1.40 | 60% | 1424 | 60% | 0 |
| momentum_rule | direct route | -0.78 | 63% | 1424 | 60% | 21,539 |
| moving_average_rule | base | -4.36 | 80% | 1754 | 60% | 33,940 |
| moving_average_rule | no costs | +0.37 | 51% | 1754 | 60% | 0 |
| moving_average_rule | direct route | -2.32 | 70% | 1754 | 60% | 22,812 |

`No costs` shows how much of the result is due to trading costs.

### Training system

- Largest difference between the resumed and the unbroken run: 0.0e+00, against a
  forecast spread of 1.3e-03. Training histories identical: yes.
- Estimated time of Phase 07: 1.3 to 3.5 hours for 546 network fits (15 to 40 epochs each),
  and 0.1 hours for LightGBM on four processes.

Futures columns that are too rare in the training window of a fold, and are therefore neutral there:

| Fold | Neutral columns |
|---|---|
| fold 1 | funding_spread_24h, relative_open_interest_change_24h, futures_basis_spread_24h |
| fold 2 | relative_open_interest_change_24h |
| fold 3 | relative_open_interest_change_24h |
| fold 4 | relative_open_interest_change_24h |
| fold 5 | none |
| fold 6 | none |

## Assumptions

- Base costs of 27 bps per rotation through USDT.
- Random strategies keep each rule's number of trades and hours in BTC within every fold.

## Hypotheses

No numbered hypothesis was tested. H1 needs the linear model, which runs in Phase 07.

## Unavailable information

- The number of epochs that real targets will need. The network has only seen shuffled targets.

## Limitations and unresolved issues

- Six folds are few. A rule can meet or miss a criterion by luck.
- Each fold starts with 10,000 XRP, so summed growth is not the result of one continuous account.
- LightGBM and PyTorch crash if they share a process on macOS. LightGBM therefore runs in separate processes.

## Reproduction

```bash
python run_phase.py --phase 6 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
