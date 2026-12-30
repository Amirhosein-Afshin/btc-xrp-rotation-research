# Phase 02: Data audit and acquisition

Generated from `configs/phase_manifest.yaml`.

**Prerequisites:** Phase 00

## Inputs

- configs/data_config.yaml
- docs/data_sources.md

## Deliverables

- immutable raw files
- metadata with SHA-256
- data availability report
- cost evidence for both trading routes

## Done when

- every dataset is marked available or unavailable from evidence
- checksums verify
- licences are recorded
- no synthetic data present

## Run

Only after the user approves this phase:

```bash
python run_phase.py --phase 2 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
