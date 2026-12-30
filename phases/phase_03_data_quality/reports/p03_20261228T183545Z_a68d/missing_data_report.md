# Missing data

Spot prices are missing for 87 hours in 25 gaps. In 25 of them
all four pairs stopped together, and in 25 Bitstamp kept trading for the whole gap. That
pattern fits outages of Binance itself, not lost files.

The last column is the change in log(BTC/XRP) from the last close before to the first close after a gap. A
strategy could not have traded during it.

| from | to | hours | all pairs missing | bitstamp trading | relative move across gap |
|---|---|---|---|---|---|
| 2018-06-26 02:00 | 2018-06-26 11:00 | 10 | yes | yes | +0.07% |
| 2018-06-27 13:00 | 2018-06-27 13:00 | 1 | yes | yes | +0.01% |
| 2018-07-04 01:00 | 2018-07-04 07:00 | 7 | yes | yes | +0.06% |
| 2018-10-19 06:00 | 2018-10-19 08:00 | 3 | yes | yes | -0.60% |
| 2018-11-14 02:00 | 2018-11-14 08:00 | 7 | yes | yes | +1.92% |
| 2019-03-12 02:00 | 2019-03-12 07:00 | 6 | yes | yes | +0.73% |
| 2019-05-15 03:00 | 2019-05-15 12:00 | 10 | yes | yes | +2.29% |
| 2019-08-15 02:00 | 2019-08-15 09:00 | 8 | yes | yes | +0.85% |
| 2019-11-13 02:00 | 2019-11-13 03:00 | 2 | yes | yes | -0.64% |
| 2019-11-25 02:00 | 2019-11-25 03:00 | 2 | yes | yes | -0.55% |
| 2020-02-09 02:00 | 2020-02-09 02:00 | 1 | yes | yes | +0.48% |
| 2020-02-19 12:00 | 2020-02-19 16:00 | 5 | yes | yes | -1.86% |
| 2020-03-04 10:00 | 2020-03-04 10:00 | 1 | yes | yes | +0.44% |
| 2020-04-25 02:00 | 2020-04-25 03:00 | 2 | yes | yes | -0.16% |
| 2020-06-28 02:00 | 2020-06-28 04:00 | 3 | yes | yes | -0.58% |
| 2020-11-30 06:00 | 2020-11-30 06:00 | 1 | yes | yes | +0.64% |
| 2020-12-21 15:00 | 2020-12-21 17:00 | 3 | yes | yes | +0.26% |
| 2020-12-25 02:00 | 2020-12-25 02:00 | 1 | yes | yes | +4.95% |
| 2021-02-11 04:00 | 2021-02-11 04:00 | 1 | yes | yes | -0.32% |
| 2021-03-06 02:00 | 2021-03-06 02:00 | 1 | yes | yes | -1.92% |
| 2021-04-20 02:00 | 2021-04-20 03:00 | 2 | yes | yes | -5.11% |
| 2021-04-25 05:00 | 2021-04-25 07:00 | 3 | yes | yes | -1.00% |
| 2021-08-13 02:00 | 2021-08-13 05:00 | 4 | yes | yes | -2.56% |
| 2021-09-29 07:00 | 2021-09-29 08:00 | 2 | yes | yes | +0.28% |
| 2023-03-24 13:00 | 2023-03-24 13:00 | 1 | yes | yes | +0.87% |

Nothing was filled. Features that need a full window will be missing after each gap.

## Largest quarterly shares, all series

| series | quarter | missing |
|---|---|---|
| BTC futures premium | 2021 Q3 | 5.4% |
| XRP futures premium | 2021 Q3 | 5.4% |
| Spot prices | 2018 Q2 | 1.5% |
| BTC open interest | 2024 Q3 | 1.2% |
| BTC futures premium | 2023 Q1 | 1.1% |
| BTC futures premium | 2026 Q2 | 1.1% |
| XRP futures premium | 2023 Q2 | 1.1% |
| XRP futures premium | 2026 Q2 | 1.1% |
