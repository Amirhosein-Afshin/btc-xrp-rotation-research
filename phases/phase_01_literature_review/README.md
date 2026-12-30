# Phase 01: Targeted literature review

Generated from `configs/phase_manifest.yaml`.

**Prerequisites:** Phase 00

## Inputs

- docs/research_hypotheses.md

## Deliverables

- docs/literature_review.md
- literature_review.csv
- research gap analysis

## Done when

- every reference has a DOI or URL that was opened and checked
- each hypothesis H1 to H10 is linked to evidence or marked unstudied
- proposed changes to features or horizons are listed for the user

## Run

Only after the user approves this phase:

```bash
python run_phase.py --phase 1 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
