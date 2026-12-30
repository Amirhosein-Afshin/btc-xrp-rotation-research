# Phase 07: Neural network and comparison models

Generated from `configs/phase_manifest.yaml`.

**Prerequisites:** Phase 06

## Inputs

- configs/optimization_config.yaml
- development folds

## Deliverables

- TCN with linear and LightGBM models on identical folds
- complete trial history
- outer-fold predictions
- H1 evidence
- one chosen candidate

## Done when

- parameters were chosen on inner folds only
- failed trials are recorded
- budget was not exceeded

## Run

Only after the user approves this phase:

```bash
python run_phase.py --phase 7 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
