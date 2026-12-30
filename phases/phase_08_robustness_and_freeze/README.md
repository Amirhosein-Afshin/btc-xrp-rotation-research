# Phase 08: Robustness, Gate 2 and freeze

Generated from `configs/phase_manifest.yaml`.

**Prerequisites:** Phase 07

## Inputs

- chosen candidate
- trial history
- outer-fold predictions

## Deliverables

- cost and seed stress tests
- value of each input group
- regime analysis
- overfitting diagnostics
- provisional verdicts on H1 to H10
- frozen specification

## Done when

- G2 criteria were evaluated exactly as configured
- the specification is frozen with a hash if G2 passed

## Run

Only after the user approves this phase:

```bash
python run_phase.py --phase 8 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
