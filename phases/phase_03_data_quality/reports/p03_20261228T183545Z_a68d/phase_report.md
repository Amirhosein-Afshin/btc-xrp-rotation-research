# Phase 03 report: data quality

## Actual observations

- 87 spot hours are missing in 25 gaps, all shared by every pair.
- 198 extreme hourly moves in development; Bitstamp confirms 195.
- 75,255 exact duplicate rows and 435 zero values were removed from open interest.
- On-chain days published later than the 24-hour minimum: 7 for BTC and 15 for XRP. Their
  recorded delay is used.
- Details: `missing_data_report.md`, `outlier_report.md`, `integrity_report.md`, `synchronization_report.md`.

## Calculated metrics

- Largest change in log(BTC/XRP) across a gap: 5.11%.
- Median difference between the direct and implied XRP/BTC price: 0.028%.

## Assumptions

- On-chain values are usable 24 hours after their day ends, or later if the recorded delay was longer.
- Open interest is usable 10 minutes after its timestamp.
- A zero open interest is an error, because positions never vanish entirely in these markets.

## Hypotheses

None was tested. No feature, label or forecast was computed.

## Unavailable information

- True publication times of on-chain data before late February 2021.
- Why Binance stopped trading in each gap. The outage explanation is inferred from the pattern.

## Limitations and unresolved issues

- The test partition starts on 2025-03-20 and is stored separately. The boundary is recorded in
  `data/metadata/partitions.json` and cannot be changed by editing the configuration.
- The loader refuses the test partition, but the raw and interim folders still contain that period.
- Open interest jumps were kept, because genuine liquidations look the same.
- Only the 1-hour base timeframe was cleaned.

## Reproduction

```bash
python run_phase.py --phase 3 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
