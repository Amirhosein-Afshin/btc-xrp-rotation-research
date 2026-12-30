# Phase 06: Simple rules, Gate 1 and training system

Generated from `configs/phase_manifest.yaml`.

**Prerequisites:** Phase 05

## Inputs

- development folds
- benchmarks

## Deliverables

- results of rules
- Gate 1 decision
- shared input preparation for all models
- training with checkpoints and resume
- measured time estimate for Phase 07

## Done when

- G1 criteria were evaluated exactly as configured
- a training run killed midway resumes to the same result
- test partition was not read

## Run

Only after the user approves this phase:

```bash
python run_phase.py --phase 6 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
