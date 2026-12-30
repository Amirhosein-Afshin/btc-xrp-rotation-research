# Changelog

Changes to code, configuration and protocol. Results belong in `RESEARCH_LOG.md`.

## 2.3.0 - 2026-12-28

- Phase 08 implemented: seeds, costs, moved settings, removal of input groups, overfitting diagnostics,
  verdicts on H1 to H10 and Gate 2.
- Open details of the Gate 2 criteria were defined before Phase 08 computed anything. The criteria did not change.

## 2.2.1 - 2026-12-28

- Phase 07 run on real targets (run p07_20261228T201108Z_a576). No model forecasts better than a constant.
  LightGBM is the candidate for Phase 08.

## 2.2.0 - 2026-12-28

- Decision: models forecast the relative return only. Direct training on XRP growth is out of scope.
- Phase 07 code written and rehearsed on shuffled targets. It has not been run on real targets.
- An interrupted Phase 07 continues from `phases/phase_07_nested_model_search/checkpoints/`.
- A killed worker or a lack of memory is no longer stored as a failed trial.

## 2.1.0 - 2026-12-28

- Phase 06 implemented: simple rules, Gate 1, shared input preparation, the three models, checkpoints with
  resume, a store of finished trials, and backtests in which a model sees its own position.
- LightGBM runs in separate processes, because it crashes beside PyTorch on macOS.
- Gate 1's random-timing percentile was defined before the rules were run: growth summed over six folds.

## 2.0.0 - 2026-12-28

Requested by the user before any model was trained. Phases 04 and 05 were run again.

- Inputs now cover seven groups with 28 columns. New: downside volatility, correlation, XRP trade imbalance,
  four market-regime columns and four portfolio-state columns. Futures columns became core inputs.
- `src/portfolio/state.py` computes the state inputs from the strategy's own trades.
- The linear model moved from Phase 06 to Phase 07, where all models run side by side. Gate 1 therefore
  judges the two simple rules only.
- Added hypotheses H9 and H10, group ablation, and requirements for checkpoints and resuming.

## 1.4.0 - 2026-12-28

- Phase 05 implemented: labels, nested folds, decision rule, exact portfolio engine, ledger and benchmarks.
- The USDT route is now the decided base case, not a provisional one.
- Added `inner_min_train_fraction` to the walk-forward settings.

## 1.3.0 - 2026-12-28

- Phase 04 implemented: feature engine, diagnostics, and leakage tests on the real development data.
- Active-address growth now uses a 7-day trailing median, and windows need 90% coverage. Both were fixed
  before any label was computed.

## 1.2.0 - 2026-12-28

- Phase 03 implemented: cleaning rules with a full correction log, availability-aware joins, quality tests.
- The development/test boundary (2025-03-20) is now fixed in Phase 03 instead of Phase 05, because the files
  are split there.
- Added `src/data/load.py`, the guarded loader for all later phases.

## 1.1.0 - 2026-12-28

- Phase 02 implemented: write-once raw store, Binance archive, Coin Metrics, Yahoo Finance and Bitstamp.
- BTC exchange net flow moved from core to reserve, because its history was rewritten in 2026. Core is now
  14 columns.
- Cost evidence uses the larger of the mean and median spread estimate. The first complete Phase 02 run used
  the mean, which understated the direct route.

## 1.0.0 - 2026-12-27

Redesign after the joint review. `MASTER_RESEARCH_PLAN.md`, section 8, maps each of the eight weaknesses
to its correction.

- Trade on expected relative return above a cost hurdle; probability thresholds removed.
- Added on-chain data (MVRV, addresses, BTC exchange flows) and hypothesis H8. Sample now starts in 2018.
- Added Gates 1 and 2, a guard on the test partition, and a forward-test phase.
- Phase 07 is now the nested model search, 08 robustness and freeze, 10 the final report, 11 the forward
  test. The former walk-forward and statistics phases were merged into these.
- Reduced version 1 to 15 feature columns, three model families and 110 trials.

## 0.2.0 - 2026-12-27

Settings taken from the user's design notes:

- Horizons 1, 4, 8 and 24 bars; additional timeframes 15m and 4h; 100 search trials per model.
- Separate buy and sell thresholds replace one threshold plus a hysteresis setting.
- TCN is the main neural model. Models may not import the portfolio or execution layers.
- Success requires beating both holding XRP and holding BTC.

## 0.1.0 - 2026-12-27

- Created the project structure, configs, phase runner, final-test lock and test contracts.
- Added five items beyond the requested tree: `run_phase.py`, `configs/phase_manifest.yaml`,
  `docs/dependency_diagrams.md`, `experiments/phase_state.json` and a README in each phase folder.
