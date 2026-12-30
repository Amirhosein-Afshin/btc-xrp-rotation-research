# Phase 02 report: data audit and acquisition

## Actual observations

- 6,122 raw files are stored (415 MB). 6,109 came from the Binance archive and match the
  checksum published with each file. The others have no published checksum; their own hash was recorded.
- The least complete core series is klines XRPUSDT 15m:
  99.871% of expected timestamps, longest gap 40 bars.
- On-chain metrics whose published history changed on more than 1% of days: btc FlowInExNtv, btc FlowOutExNtv, btc SplyExNtv, xrp TxTfrCnt.
- Repeated timestamps, kept as downloaded: metrics BTCUSDT: 75,255.
- Full tables: `data_availability_report.md`, `onchain_revisions.md` and `cost_evidence.md`.

## Calculated metrics

- Average one-way cost on the sampled days: 25.5 bps through USDT and
  14.7 bps directly. The configured base case is 27 and 15.5 bps.
- Completeness compares rounded timestamps with a regular grid up to the sample end.

## Assumptions

- Fees of 10 bps per leg and slippage of 2 bps per leg are assumed, not measured.
- The Coin Metrics API is assumed to carry the same non-commercial licence as the GitHub files.

## Hypotheses

None was tested. No return, feature or forecast was computed.

## Unavailable information

- Liquidations, XRP exchange flows, and order book history before 2023.
- On-chain values as first published before March 2026: the public file history starts there.
- The user's own fee tier.

## Limitations and unresolved issues

- The interim files contain the test period. No price statistic or chart of that period was produced.
  Phase 03 separates the partitions.
- Gaps were counted, not filled or explained. That is Phase 03.
- Spread estimates rest on 7 days.

## Reproduction

```bash
python run_phase.py --phase 2 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```

Stored files are verified against their recorded hashes and not downloaded again. Sources that can revise
history are kept under the snapshot name in `configs/data_config.yaml`.
