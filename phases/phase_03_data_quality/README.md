# Phase 03: Data cleaning and quality control

Generated from `configs/phase_manifest.yaml`.

**Prerequisites:** Phase 02

## Inputs

- data/raw
- data/metadata

## Deliverables

- cleaned dataset with availability timestamps
- missing data and outlier reports
- cross-source price comparison
- on-chain revision report
- coverage chart

## Done when

- every value has an availability timestamp
- automated quality tests pass
- each correction is logged
- no return chart of the test period is produced

## Run

Only after the user approves this phase:

```bash
python run_phase.py --phase 3 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
