# Phase 00 report: architecture

## Architecture

- `run_phase.py` runs one approved phase. It refuses to start without approval, completed
  prerequisites, valid configs and code for that phase.
- Each phase has its own entry point, `phases/<phase>/code/run.py`; shared logic lives in `src/`.
- Outputs are written to a folder named after the run, so reruns never overwrite earlier results.
- Gates 1 and 2 stop the study early if the evidence is weak. Passing a failed gate needs a
  written reason, which is logged.
- `src/validation/partitions.py` refuses the test partition before the final test is claimed.
- Rerunning a phase marks every completed phase that depends on it as stale.
- `src/validation/final_test_lock.py` lets the final test start once, on a specification whose hash
  was fixed in Phase 08.
- Diagrams: `docs/dependency_diagrams.md` and this run's `figures/` folder.

## Actual observations

- All required files and directories exist, and the configs pass validation.
- Pinned packages not installed in this interpreter: torch, xgboost, lightgbm, ccxt.
- Installed at a different version from the pin: pandas, numpy, scipy, scikit-learn, statsmodels, matplotlib, PyYAML, pyarrow, pytest.
- No dataset is stored in `data/` and no model was trained. Sources were sampled outside the
  project to check coverage; see `docs/data_sources.md`.

## Calculated metrics

See `configuration_overview.md`. One full rotation is assumed to cost
27 bps, so a round trip costs 54 bps. The direct route is assumed to
cost 15.5 bps one way.

## Assumptions

Listed with their reasons in `docs/methodology.md`, under "Decisions".

## Hypotheses

H1 to H8 are untested. Their decision rules are in `docs/research_hypotheses.md`.

## Unavailable information

- Liquidation history: not available for the sample. Order book history starts in 2023 only.
- Exchange flows for XRP: not published in the free on-chain data.
- Historical spreads and the user's fee tier: assumed.

## Limitations and unresolved issues

- Contract tests for Phases 03 to 05 are skipped until those phases run.
- The approval check is a procedural control: it records what the operator enters and cannot
  verify who entered it.
- The folder is not a Git repository, so files are not version-controlled.

## Reproduction

```bash
python run_phase.py --phase 0 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
