# BTC/XRP rotation research

Can a strategy that switches between BTC and XRP end with more XRP than it started with, after realistic costs?

**Short answer so far: not reliably.** The best model, LightGBM, gained on paper but failed 3 of 8 robustness criteria, including beating a simple 50/50 mix. The final test period stays locked and unread.

![Models compared on six outer folds](docs/figures/models_compared.png)

## Results on development data

| Method | Summed log growth in XRP, six folds | Folds with a gain |
|---|---|---|
| Fixed 50/50 mix | +0.65 | 3 |
| LightGBM | +0.56 | 3 |
| Hold XRP | 0 | - |
| Hold BTC | -0.37 | 3 |
| Neural network (TCN) | -1.54 | 1 |
| Linear model | -2.28 | 2 |

Without its five best trades, LightGBM's result falls to -0.99, and its estimated probability of overfitting is 0.48 (limit 0.30). Details: [Phase 08 report](phases/phase_08_robustness_and_freeze/reports/p08_20261228T223054Z_579e/phase_report.md).

## How the study is built

- **Data:** hourly Binance prices, futures data and on-chain metrics, 2018 to 2026. Files are recorded with SHA-256 hashes.
- **Validation:** nested walk-forward with purging and embargo; 110 parameter sets fixed before the first model was trained.
- **Costs:** 27 basis points per switch, charged by one portfolio engine that all models share.
- **Gates:** two pass/fail checkpoints with written criteria. Both failed. Going on after the first needed a logged reason.
- **Tests:** 172, of which 28 need the market data and are skipped without it.

## Status

Phases 00 and 02 to 08 are complete. The literature review (01), final report (10) and forward test (11) are open.

The repository holds the latest run of each phase. Market data, trained models and logs are left out. On-chain data come from Coin Metrics (CC BY-NC 4.0).

## Start here

| Question | File |
|---|---|
| Where does the project stand? | `PROJECT_STATUS.md` |
| What is the plan, and why? | `MASTER_RESEARCH_PLAN.md` |
| Which decisions are fixed or open? | `docs/methodology.md` |
| Where do the data come from? | `docs/data_sources.md` |
| How is leakage prevented? | `docs/validation_protocol.md` |
| What was run, and who approved it? | `RESEARCH_LOG.md` |

## Setup

Python 3.12 or later; the pins were resolved for Python 3.14 on macOS arm64.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

XGBoost and LightGBM also need the OpenMP runtime (`libomp`) on macOS. Phase 06 checks this
before training.

Secrets, if ever needed, are read from the environment variables named in
`configs/project_config.yaml`. Public market data needs none.

## Running a phase

```bash
.venv/bin/python run_phase.py --status
```

```bash
.venv/bin/python run_phase.py --phase 1 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```

The runner executes that phase and stops. It refuses if approval is missing, a prerequisite is
incomplete, the configs disagree, or the phase's code has not been written. It also refuses to go past
a failed gate unless `--override-gate "REASON"` is given; the reason is logged.

Exit codes: 0 complete, 1 the phase ran and failed, 2 refused.

## Tests

```bash
.venv/bin/python -m pytest
```

Tests marked `phase(n)` define what Phase n must satisfy. They are reported as skipped until
that phase runs, and then become mandatory.

## Layout

- `configs/`: every setting, the gate criteria and the phase manifest
- `src/`: shared code
- `phases/`: per-phase code, outputs, reports, figures and logs, one folder per run
- `data/`: raw files are never modified after download
- `experiments/`: registry, trial history, phase and gate state

*Built with AI-assisted coding (Claude Code). Research only, not investment advice.*
