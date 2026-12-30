# Phase 11: Forward test on new data

Generated from `configs/phase_manifest.yaml`.

**Prerequisites:** Phase 09

## Inputs

- frozen specification
- market data after the sample end

## Deliverables

- paper-trading ledger
- comparison with the final test

## Done when

- minimum days and trades are reached
- the specification was not changed

## Run

Only after the user approves this phase:

```bash
python run_phase.py --phase 11 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
