# Phase 05: Target, splits and portfolio engine

Generated from `configs/phase_manifest.yaml`.

**Prerequisites:** Phase 03, Phase 04

## Inputs

- feature matrix
- configs/backtest_config.yaml

## Deliverables

- labels
- portfolio-state inputs
- nested walk-forward folds
- decision rule
- portfolio engine and ledger
- benchmark implementations
- trading route decision

## Done when

- hand-computed accounting tests pass
- ledger replay reproduces balances
- test partition cannot be loaded

## Run

Only after the user approves this phase:

```bash
python run_phase.py --phase 5 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
