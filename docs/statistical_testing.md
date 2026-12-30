# Statistical testing

## When

Robustness and overfitting tests run in Phase 08, before the freeze, while a weak candidate can still be
rejected. Phase 09 reports the test result with intervals. Phase 10 combines the evidence.

## Unit of evidence

Overlapping labels and long holding periods make consecutive observations dependent. Intervals use a
block bootstrap with blocks of 2, 7 and 21 days, all longer than the label horizon.

## Tests

| Question | Method | Caution |
|---|---|---|
| Is growth above a benchmark? | Block bootstrap of paired log growth | Few trades give wide intervals |
| Is the timing skilful? | 1,000 random strategies with the same trades and time in BTC | Tests timing, not the amount of BTC held |
| Do two forecasts differ? | Diebold-Mariano with autocorrelation-robust variance | Needs adjustment for nested models |
| Is the best of many real? | White's Reality Check or Hansen's SPA | Needs every strategy tried |
| Is the Sharpe ratio inflated by search? | Deflated Sharpe Ratio | Depends on the effective number of trials |
| Is the selection overfitted? | Probability of Backtest Overfitting | Uses the complete trial history |
| Ten hypotheses at once | Holm correction | Applied to H1 to H10 together |

## Robustness

- Costs at 1, 1.5, 2 and 3 times the base, on both routes.
- Five seeds for LightGBM and the TCN.
- Results by market regime and by year, including from 2021 only for on-chain data.
- Results without the five best trades.
- Parameters moved 10% around the chosen values.
- Removal of each of the seven input groups, one at a time.

## Definitions used in Phase 08

Fixed on 2026-12-28, after Phase 07 was seen and before anything in Phase 08 was computed.

- The growth of a model is its mean daily log growth over the five seeds. Hypotheses are tested on the
  candidate's model family. The other family is shown beside it.
- Removing a group sets its columns to their neutral value. Rows and settings stay the same.
- p-values are two-sided and come from the centred block bootstrap. The largest over the three block
  lengths is used. H5 has two comparisons, so its smaller p-value is doubled.
- H4 compares squared-error gain when BTC volatility is above and below its median of the past year.
- H6 counts choices as stable if the largest chosen buy hurdle is at most twice the smallest.
- H7 needs both models to stay below the margin, so the larger p-value counts.
- A verdict is `supported` if the effect has the claimed sign, every interval excludes 0 and the
  Holm-adjusted p-value is below 0.05; `not supported` if every interval excludes 0 on the other side;
  and otherwise `inconclusive`.

## Reporting

Effect size and interval come before any p-value. Statistical and economic significance are stated
separately. Annualized figures from short periods are labelled as such.
