# Phase 04 report: features

## Actual observations

- 24 columns in six groups were computed for 59,616 development hours. The seventh group,
  portfolio state, depends on our own trades and is computed by the portfolio engine (Phase 05).
- The 21 columns with full history are all present in 98.6% of hours.
- All 24 columns, including the 3 from futures markets, are present in 28,618 hours, from 2021-12-02.
- Most often missing after its first value: `futures_basis_spread_24h`, 0.74% of hours.

| Group | Columns |
|---|---|
| price momentum | 5 |
| risk volatility | 3 |
| statistical relations | 3 |
| order flow volume | 3 |
| derivatives | 3 |
| market regime | 7 |

## Calculated metrics

- Pairs with rank correlation above 0.95: 0; above 0.7: 4.
- Effective number of independent columns: 11.4 of 21.
- Largest yearly shift of a median: `xrp_trade_imbalance_24h`, 1.6 interquartile ranges.
- Tables: `feature_summary.md` and `redundancy_report.md`.

## Assumptions

- A window counts as full with 90% of its hours. A stricter rule would discard 6.7% of hours for weekly windows.
- A futures column that is missing is not an error. Models receive a neutral value and a flag.
- Active addresses are smoothed with a 7-day trailing median, chosen from the size of their jumps alone.

## Hypotheses

None was tested. No label or future return was computed, so nothing here says whether a feature predicts.

## Unavailable information

- Bid-ask spread and book depth features (36, 37) have no history for the sample.
- BTC exchange flows (44) were excluded in Phase 02.

## Limitations and unresolved issues

- Features are not scaled. Scaling is fitted inside each training fold later.
- Test-period features do not exist yet. Phase 09 computes them with this same code.
- Shifting medians mean that some features behave differently from year to year.

## Reproduction

```bash
python run_phase.py --phase 4 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
