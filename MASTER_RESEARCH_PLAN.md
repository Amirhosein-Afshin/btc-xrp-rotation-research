# Master research plan

Version 2.3.0, 2026-12-28. This is the main project document. It replaces the plan in the original
brief wherever the two differ; the changes are listed at the end.

## 1. Question

Starting with 10,000 XRP, can switching between XRP and BTC end with more XRP, after costs, on data
that played no part in the design?

    Final_XRP_Return = Final_XRP_Balance / 10,000 - 1

Holding XRP returns exactly 0% on this measure. A useful strategy must beat that **and** holding BTC.

## 2. How a decision is made

1. **Forecast.** A model predicts `R`, BTC's log return minus XRP's over the next 24 hours.
2. **Hurdle.** Hurdle = one-way switching cost x cost multiple + safety margin.
3. **Decision.** Holding XRP, switch to BTC only if the forecast is above the hurdle. Holding BTC,
   switch back only if it is below minus the hurdle. Otherwise do nothing.
4. **Execution.** Trade at the next hourly open, paying fee, half-spread and slippage.

Models only forecast. One shared portfolio engine makes every trade, so differences between models
cannot come from different accounting.

## 3. Data

| Block | Source | From | Role |
|---|---|---|---|
| Hourly prices, volume, taker flow | Binance archive | 2018-05 | Core |
| MVRV, active addresses | Coin Metrics, GitHub and API | 2014-08 | Core |
| Funding rate, futures premium | Binance archive | 2020-01 | Core, with a flag |
| Open interest | Binance archive | 2021-12 for XRP | Core, with a flag |
| Daily and hourly prices | Yahoo Finance, Bitstamp | 2014 / 2017 | Cross-check only |

Study sample: 2018-06-01 to 2026-12-01. On-chain history before 2018 gives long rolling windows a
full warm-up. Details and limits are in `docs/data_sources.md`.

## 4. Scope of version 1

- 28 inputs in seven groups: price and momentum, risk and volatility, statistical relations, order flow and
  volume, derivatives, market regime, and portfolio state. Three flags mark missing futures data.
- Horizons of 24 hours (main) and 8 hours (check).
- A TCN as the main model. A linear model and LightGBM run beside it for comparison, and two simple rules
  come first.
- 110 search trials, fixed in advance.
- Full rotation between the two assets.

Everything else waits. Each addition is a new, counted trial.

## 5. Path

| Phase | Purpose | Ends with |
|---|---|---|
| 00 | Build and validate the project | Structure, runner, tests |
| 01 | Targeted literature review | Evidence for or against each hypothesis |
| 02 | Audit and download data | Immutable raw files, cost evidence |
| 03 | Clean and check data | Dataset with availability timestamps, fixed test boundary |
| 04 | Build features | 24 columns in six groups; the seventh comes from the portfolio engine |
| 05 | Target, folds, portfolio engine | Tested ledger and benchmarks |
| 06 | Simple rules; training system with checkpoints | **Gate 1:** any sign of profit after costs? |
| 07 | TCN beside linear and LightGBM models, nested search | One chosen candidate |
| 08 | Robustness | **Gate 2:** robust enough? Then freeze |
| 09 | Final test, once | The headline result |
| 10 | Final report | Complete report, positive or negative |
| 11 | Forward test | At least 180 days and 30 trades on new data |

Phases 01 and 02 are independent of each other. Phases 10 and 11 both follow Phase 09.

## 6. Gates

Criteria are in `configs/evaluation_config.yaml` and are fixed before any analysis.

**Gate 1, after Phase 06.** At least one of the two simple rules must have positive median growth, be positive
in 4 of 6 folds, and beat 90% of random strategies with the same number of trades and time in BTC.

**Gate 2, after Phase 08.** The candidate must beat holding XRP, holding BTC and a 50/50 mix; stay
profitable at 1.5 times the costs and without its five best trades; be positive in 4 of 5 seeds; have
at least 30 trades; and have an estimated probability of overfitting of at most 30%.

If a gate fails, the runner blocks the next phase and allows the final report, because a negative
result is a result. Going on anyway needs a written reason, which is logged.

## 7. Rules

1. One phase per approval. The runner stops after each phase.
2. Nothing is fabricated. Unavailable data are marked unavailable.
3. Test data cannot be loaded before Phase 09, and the final test runs once.
4. Every trial counts, including failed ones and changes of feature, horizon or timeframe.
5. Decision rules are written before the experiment they judge.
6. A run expected to take over 15 minutes is announced first, saves itself and can be resumed.

## 8. Changes from the original brief

| Weakness | Correction | Enforced by |
|---|---|---|
| 1. Target measured XRP's dollar return | BTC minus XRP log return | Label contract test |
| 2. A high probability is not a profit | Forecast size, trade only above cost plus margin | Decision-rule contract test |
| 3. Short horizons cannot cover costs | 24 h main, 8 h check; 1 h and 4 h dropped | Config |
| 4. Minimum trade size never binds in full rotation | Removed; partial rotation is a later experiment | Config |
| 5. Final XRP alone is a fragile way to choose | Choose on fold median, drawdown and dispersion; more benchmarks | Evaluation config, Gate 2 |
| 6. Too many choices for the data | At most 30 inputs, 3 model families, 110 trials, longer sample | Config validation |
| 7. Robustness came after the final test | Nested walk-forward, robustness before the freeze | Phase order, Gate 2 |
| 8. Uncertain data, imperfect test independence | Coverage audited, on-chain added, forward test added | Data audit, Phase 11 |

On 2026-12-28 the user replaced the 14 columns by inputs from seven groups. More inputs make overfitting
easier, so Phase 08 measures what each group contributes, and Gate 2 stays as strict as before.
