# Validation protocol

## Partitions

| Partition | Share | Use |
|---|---|---|
| Development | First 80% | Training and validation, through nested walk-forward |
| Test | Last 20% | Phase 09 only, once |
| Forward | After 2026-12-01 | Phase 11, with the frozen specification |

This replaces the fixed 60/20/20 split. Development is still 80% of the data, but validation moves
through it instead of resting on a single period. Phase 03 wrote the boundary once: the test starts
on 2025-03-20 00:00 UTC. It is stored in `data/metadata/partitions.json`, and a configuration that implies
another date is refused. Tables are split by the time a value became available, so the development files hold
nothing published after the boundary.

## Nested walk-forward

- **Outer folds (6)** estimate performance. Each trains on the past and predicts the next block.
- **Inner folds (3)** lie inside each outer training window. Features, parameters and hurdles are chosen
  there.
- A candidate is therefore never judged on the data that chose it.

Expanding windows are primary; rolling windows are a robustness check. Dates and purged row counts are
stored for every fold.

Comparing many candidates on the same outer folds can still overfit them. That is why trials are
limited and counted, and why Gate 2 includes an overfitting estimate.

## Preventing leakage

| Risk | Control |
|---|---|
| Training label extends into validation | Purge rows whose label ends at or after the validation start |
| Residual serial dependence | Extra embargo of 72 bars |
| Scaling with future statistics | Fit all transformations inside each training fold |
| On-chain data published late | Wait 24 hours after the day ends, or longer if the recorded delay was longer |
| On-chain data revised later | Compare earlier published versions; show results from 2021 separately |
| Mixing timeframes | Use a daily value only after it is available; never join on its date |
| Features that see the future | Recompute with the future deleted; past values must be identical |
| Same-bar execution | Trade no earlier than the next bar's open |
| Late values replacing newer ones | The join keeps the most recent day already published |
| Reading the test early | All later phases load through `src/data/load.py`, which refuses it before Phase 09 |

In forward-only validation the purge does the main work; the embargo is an additional margin.

## Learned models

- All models receive the same prepared inputs. Scaling is fitted on the training rows of each fold.
- The network stops training when its loss stops falling on the last 15% of its training window. That part is
  separated by the label span and never overlaps the validation block.
- Portfolio state in training comes from random position paths. In a backtest it comes from the model's own trades.
- All 110 parameter sets are drawn before the first model is trained (`src/optimization/trials.py`).
- Network training saves itself after every epoch, and every finished trial is stored. An interrupted run
  resumes and gives the same result as an unbroken one.

## Final test

1. Phase 08 evaluates Gate 2, then freezes the model, features, preprocessing, hurdles and costs, and
   stores a hash.
2. Phase 09 claims a lock before reading test data. The lock is never released, even after a crash,
   because partial results may already have been seen.
3. Any later change is exploratory and needs new data.

These controls guard against accidents. They cannot stop someone from reading the files directly.
