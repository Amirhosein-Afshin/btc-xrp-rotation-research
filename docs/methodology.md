# Methodology

## Pipeline

1. Decide at the close of hour `t`, using only values available by then.
2. Forecast the BTC-minus-XRP return over the next `H` hours.
3. Trade at the open of `t+1` if the forecast exceeds the hurdle.
4. Record each fill in a ledger from which balances can be rebuilt.
5. Choose between candidates on development folds; test the chosen one once.

## Decisions

Requested by the user on 2026-12-27, by asking for all eight weaknesses to be corrected:

| ID | Decision |
|---|---|
| D1 | Target is `log(BTC[t+H]/BTC[t]) - log(XRP[t+H]/XRP[t])` |
| D2 | Trade on expected return above cost, not on probability |
| D3 | Horizons are 24 and 8 hours on 1-hour bars |
| D4 | Full rotation; no minimum trade size parameter |
| D5 | Choose on median fold growth, drawdown and dispersion |
| D6 | Three model families, 110 trials (the original 14 columns were replaced by D9) |
| D7 | Nested walk-forward; robustness before the freeze |
| D8 | On-chain data from GitHub and other sources; forward test |

Requested by the user on 2026-12-28, before any model was trained:

| ID | Decision |
|---|---|
| D9 | Inputs cover seven groups: price, risk, relations, flow, derivatives, regime, portfolio state |
| D10 | Comparison models run beside the neural network in Phase 07 and in the final test |
| D11 | Long runs are announced in advance, saved automatically and can be resumed |

Values chosen while implementing them, which the user can still change:

| ID | Choice | Needed before | Reason |
|---|---|---|---|
| C1 | Sample 2018-06-01 to 2026-12-01 | Phase 02 | Starts with the first full month of XRPUSDT |
| C2 | Costs of 27 bps through USDT, 15.5 bps direct | Phase 05 | Assumed fee of 10 bps per leg; spreads agree with Phase 02 estimates |
| C3 | USDT route as the base case | Decided in Phase 05 | The direct route is cheaper on paper, but its market has become thin |
| C11 | Inner folds start after half of each outer training window | Phase 05 | Leaves inner models at least one year of training data |
| C4 | Trials: 20 linear, 60 LightGBM, 30 TCN | Phase 07 | Replaces 100 per model, in line with D6 |
| C5 | Gate thresholds in `evaluation_config.yaml` | Phase 06 | Judgement, fixed in advance |
| C7 | BTC exchange flows left out of the core features | Phase 04 | Phase 02 found their history was rewritten in 2026 |
| C6 | Test period is the last 20%, from 2025-03-20 | Fixed in Phase 03 | About 20 months |
| C9 | Windows need 90% of their hours | Phase 04 | A full window would discard 6.7% of hours for weekly features |
| C10 | Active addresses smoothed over 7 days | Phase 04 | XRP counts jump up to 30-fold between days |
| C12 | 24 market columns, 4 state columns and 3 flags | Phase 04 | At least three inputs per group |
| C13 | A late column is used in a fold only if 25% of its training rows have it | Phase 07 | Less would be too little to learn from |
| C14 | Scaled inputs are cut at 8 interquartile ranges | Phase 07 | A single spike must not dominate training |
| C16 | Models are trained to forecast the relative return R. Training directly on XRP growth was considered and rejected by the user before any model was trained on real targets | Before Phase 07 | One method, decided without seeing results |
| C15 | Early stopping on the last 15% of each training window | Phase 07 | Keeps validation blocks unseen |
| C8 | Hours with no volume or no bar are not tradable | Phase 05 | Binance was halted; a price without trades cannot be used for a fill |

## Why short horizons were dropped

Switching from the wrong asset to the right one gains about `E|R|` and costs `c`. With hit rate `p`
and moves equally large when right and wrong, a switch pays if `(2p - 1) * E|R| > c`. Assume a normal
distribution, 3% daily relative volatility and `c` = 27 bps:

| Horizon | Average move | Hit rate needed |
|---|---|---|
| 1 hour | 0.49% | 78% |
| 8 hours | 1.38% | 60% |
| 24 hours | 2.39% | 56% |

This was a rough guide under an assumed volatility. Phase 05 measured the average move on development data:
1.33% over 8 hours and 2.44% over 24 hours, which require hit rates of 60.2% and 55.5%. A position kept for several horizons pays the cost only once.

## How much evidence there is

The sample has 3,105 days, so there are about 2,480 non-overlapping 24-hour windows for development and
620 for the test. With 620 independent windows the standard error of a hit rate is about 2 percentage
points. An edge of 1 or 2 points could not be told apart from luck. XRP's relative return is also
concentrated in a few news-driven episodes, which reduces the real amount of evidence further.

## What a lock cannot do

The test period is in the past. The people and the AI model designing this study may already know
broadly how BTC and XRP moved, and the source check displayed prices from just after it ended. Phase 09
is therefore strong but imperfect evidence. Phase 11 uses data that did not exist when the design was
fixed, and it is the only truly independent test.
