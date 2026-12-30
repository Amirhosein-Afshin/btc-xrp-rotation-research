# Integrity

Every rule is listed, including those that found nothing. Counts are split at 2025-03-20.

| rule | series | development | test | action | reason |
|---|---|---|---|---|---|
| missing bar | BTCUSDT | 87 | 0 | left empty | No bar was published; not filled |
| zero volume | BTCUSDT | 4 | 0 | kept, marked not tradable | Price is the last trade before a halt |
| missing bar | XRPUSDT | 87 | 0 | left empty | No bar was published; not filled |
| zero volume | XRPUSDT | 4 | 0 | kept, marked not tradable | Price is the last trade before a halt |
| missing bar | XRPBTC | 87 | 0 | left empty | No bar was published; not filled |
| zero volume | XRPBTC | 4 | 0 | kept, marked not tradable | Price is the last trade before a halt |
| missing bar | ETHUSDT | 87 | 0 | left empty | No bar was published; not filled |
| zero volume | ETHUSDT | 4 | 0 | kept, marked not tradable | Price is the last trade before a halt |
| short bar | any pair | 9 | 0 | kept, marked | Trading stopped within the hour |
| premium bar without updates | BTCUSDT | 26 | 0 | removed | No observation in the hour |
| exact duplicate row | BTCUSDT open interest | 75,255 | 0 | removed | Identical copy |
| zero open interest | BTCUSDT open interest | 337 | 19 | removed | Impossible value |
| open interest jump | BTCUSDT open interest | 4 | 0 | kept | May be genuine |
| premium bar without updates | XRPUSDT | 5 | 0 | removed | No observation in the hour |
| exact duplicate row | XRPUSDT open interest | 0 | 0 | removed | Identical copy |
| zero open interest | XRPUSDT open interest | 59 | 20 | removed | Impossible value |
| open interest jump | XRPUSDT open interest | 10 | 0 | kept | May be genuine |
| publication time unknown | btc on-chain | 4,439 | 0 | 24 h lag assumed | Computed in a later batch |
| published late | btc on-chain | 4 | 3 | recorded delay used | Took longer than the minimum lag |
| publication time unknown | xrp on-chain | 2,980 | 0 | 24 h lag assumed | Computed in a later batch |
| published late | xrp on-chain | 15 | 0 | recorded delay used | Took longer than the minimum lag |

Exact times are in `outputs/p03_20261228T183545Z_a68d/corrections_detail.csv`.

## Tables written

| table | partition | rows | first available at | last available at |
|---|---|---|---|---|
| market_1h | development | 60,360 | 2018-05-01 01:00 | 2025-03-20 00:00 |
| market_1h | test | 14,904 | 2025-03-20 01:00 | 2026-12-01 00:00 |
| funding_BTCUSDT | development | 5,716 | 2020-01-01 00:00 | 2025-03-20 00:00 |
| funding_BTCUSDT | test | 1,862 | 2025-03-20 08:00 | 2026-11-30 16:00 |
| premium_BTCUSDT | development | 45,525 | 2020-01-01 01:00 | 2025-03-20 00:00 |
| premium_BTCUSDT | test | 14,880 | 2025-03-20 01:00 | 2026-12-01 00:00 |
| open_interest_BTCUSDT | development | 477,380 | 2020-09-01 00:10 | 2025-03-20 00:00 |
| open_interest_BTCUSDT | test | 178,827 | 2025-03-20 00:05 | 2026-12-01 00:05 |
| funding_XRPUSDT | development | 5,700 | 2020-01-06 08:00 | 2025-03-20 00:00 |
| funding_XRPUSDT | test | 1,862 | 2025-03-20 08:00 | 2026-11-30 16:00 |
| premium_XRPUSDT | development | 45,442 | 2020-01-06 09:00 | 2025-03-20 00:00 |
| premium_XRPUSDT | test | 14,880 | 2025-03-20 01:00 | 2026-12-01 00:00 |
| open_interest_XRPUSDT | development | 346,823 | 2021-12-01 00:10 | 2025-03-20 00:00 |
| open_interest_XRPUSDT | test | 178,826 | 2025-03-20 00:05 | 2026-12-01 00:05 |
| onchain_btc | development | 5,919 | 2009-01-05 00:00 | 2025-03-20 00:00 |
| onchain_btc | test | 622 | 2025-03-21 00:00 | 2026-12-02 00:00 |
| onchain_xrp | development | 4,460 | 2013-01-03 00:00 | 2025-03-20 00:00 |
| onchain_xrp | test | 622 | 2025-03-21 00:00 | 2026-12-02 00:00 |
