# Phase 04: Feature engineering

Generated from `configs/phase_manifest.yaml`.

**Prerequisites:** Phase 03

## Inputs

- data/processed
- configs/feature_config.yaml

## Deliverables

- 24 columns in six groups on development data
- completed feature dictionary
- redundancy report on development data

## Done when

- deleting the future changes no feature value
- inputs stay within their limit

## Run

Only after the user approves this phase:

```bash
python run_phase.py --phase 4 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
