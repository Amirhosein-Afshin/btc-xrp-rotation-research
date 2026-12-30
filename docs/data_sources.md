# Data sources

Coverage was first observed on 2026-12-27 by listing archives. Phase 02 confirmed it on 2026-12-28 by
downloading and reading the files; its reports hold the exact counts.

## Market data: Binance public archive

| Dataset | BTC from | XRP from | To | Use |
|---|---|---|---|---|
| Spot hourly klines, USDT pairs | 2017-08 | 2018-05 | 2026-11 | Core |
| Spot hourly klines, XRPBTC | 2017-11 | 2017-11 | 2026-11 | Direct-route costs |
| Funding rate | 2020-01 | 2020-01 | 2026-11 | Core, with a flag |
| Premium index klines | 2020-01 | 2020-01 | 2026-11 | Core, with a flag |
| Daily metrics, including open interest | 2020-09-01 | 2021-12-01 | 2026-12-26 | Core, with a flag |
| Futures book depth | 2023-01-01 | 2023-01-01 | 2026-12-26 | Exploratory only |
| Futures best bid and ask | 2023-05-16 | 2023-05-16 | 2024-03-30 | Spread calibration |
| Liquidations, USDT-margined | none | none | | Unavailable |
| Liquidations, coin-margined | 2023-06-25 | 2023-06-25 | 2024-10 | Too short, not used |

No daily or monthly file is missing inside these ranges, but some files have gaps. All four spot pairs
have the same number of missing hours, 87 of 75,264 for BTCUSDT; for BTCUSDT, XRPUSDT and XRPBTC the missing
hours are identical, and the last is in March 2023. BTC open interest contains 75,255 exact duplicate
rows between 2020-09 and 2021-06.

## On-chain data: Coin Metrics

| Metric | BTC from | XRP from |
|---|---|---|
| MVRV (`CapMVRVCur`) | 2010-07-18 | 2014-08-15 |
| Market cap, USD price | 2010-07-18 | 2014-08-15 |
| Active addresses, transactions, transfers, supply | 2009-01-03 | 2013-01-01 |
| Exchange inflow, outflow and supply on exchanges | 2011-04-24 | not published |
| Hash rate | 2009-01-09 | does not apply |

- **GitHub** (`coinmetrics/data`): daily CSV files, last date 2026-05-23. The repository has not been
  updated since then, so it cannot cover the whole sample alone.
- **Community API:** the same daily metrics up to 2026-12-26, without a key. Used after the GitHub
  archive ends, after checking that the overlapping dates agree.
- Realized cap is not provided directly. It can be derived as market cap divided by MVRV.
- MVRV has no gaps between its first and last dates in either file.

### Publication delay

The files include the time each day's data was completed.

- From about March 2021, the typical delay after the day ends is 2 to 6 hours for BTC and about 1 hour
  for XRP. Some days took much longer: up to about 5 days for BTC, and about 12 days for XRP in 2022.
- Before that, the recorded times belong to one batch at the end of February 2021 that computed the whole
  history. The true delay is unknown.

Rule: a value for day D is usable 24 hours after D ends, or later if the recorded delay was longer.
Values computed in that batch are treated as published after 24 hours.

### Revisions

The public GitHub history only starts on 2026-03-26. Phase 02 compared three versions (March, April and
May 2026) with the values served in December 2026:

| Metric | Days changed by more than 0.1% | Typical change on those days |
|---|---|---|
| MVRV, market cap, price, active addresses, supply, transactions | 0% | none |
| BTC exchange inflow and outflow | 98% | about 66% |
| BTC held on exchanges | 99% | about 36% |
| XRP transfer count | 99% | about 19% |

The BTC exchange series were recalculated between mid-April and late May 2026. Their history now reflects
what was known in 2026 about which addresses belong to exchanges, so using them in a backtest would let
later knowledge leak into the past. They are excluded from the core features, as is the transfer count.

MVRV and active addresses were stable over these nine months. That does not show they were never revised
before March 2026, so results are also shown separately for 2021 onwards.

### Bursts in XRP addresses

XRP's daily active addresses sometimes multiply or divide by 10 to 30 from one day to the next, mainly in early
2020. The raw values are kept. The growth feature uses a 7-day trailing median, which halves its largest value
(from 4.0 to 2.0 in log units). The window was chosen without looking at any future return.

### Interpretation of XRP on-chain metrics

MVRV was designed around coins that move between addresses, as in Bitcoin. XRP uses accounts, and
large amounts sit in escrow or with one company. XRP's MVRV may therefore mean something different.
It is included as a hypothesis (H8), not as an established signal.

### Licence

The GitHub data are licensed CC BY-NC 4.0: attribution is required and commercial use is not allowed.
Trading your own money on them may or may not count as commercial; that is not settled here. Check the
terms before any use beyond research.

## Cross-checks

- **Yahoo Finance:** daily BTC-USD from 2014-09-17, XRP-USD from 2017-11-09. The endpoint is unofficial
  and prices are aggregated, so it is used only to detect errors.
- **Bitstamp:** hourly BTC/USD and XRP/USD exist for January 2017, but early XRP bars show zero volume.

On development data the median difference from Binance is 0.06% (BTC) and 0.07% (XRP) hourly against
Bitstamp, and 0.09% and 0.15% daily against Yahoo. About 800 hours differ from Bitstamp by more than 2%, nearly
all in late 2018 and the second quarter of 2019. Both assets shift together, which points to USDT trading
away from one dollar. The BTC/XRP ratio, which this study depends on, differs by more than 2% in only 12 hours.

## Costs observed once

At one moment on 2026-12-27 the spread was one tick on all three pairs. One tick was about 6.2 bps on
XRPBTC, 1.3 bps on XRPUSDT and close to 0 on BTCUSDT. The visible size on XRPUSDT's bid and on both
sides of XRPBTC exceeded 10,000 XRP. One snapshot says nothing about history or stressed markets.

## Costs estimated in Phase 02

Spreads were estimated from trades on seven ordinary days between 2018 and 2024. With the assumed fees and
slippage they support the configured 27 bps through USDT and 15.5 bps direct. The direct route is cheaper on
every sampled day, but its liquidity has fallen: 10,000 XRP was about 0.5% of a median hour's volume in 2018
and 2.6% in early 2025.

## A disclosure about the test period

This check displayed current BTC and XRP prices, which come just after the test period ends. Whoever
designs the study therefore knows roughly where the test period finished. See `methodology.md`.
