# Outliers

An hour is flagged if its return exceeds 12 times the typical move of the previous 168 hours. A flag is a
question, not an error. It is confirmed if Bitstamp's return for the same hour is within half its size.

| Pair | Flagged in development | Confirmed by Bitstamp | Flagged in test |
|---|---|---|---|
| BTCUSDT | 98 | 95 | 9 |
| XRPUSDT | 100 | 100 | 18 |

No price was removed or changed. The test column is a count only.

## Not confirmed

| symbol | open time | log return | bitstamp log return | robust z | confirmed |
|---|---|---|---|---|---|
| BTCUSDT | 2018-10-15 06:00 | +0.101 | +0.047 | +47 | no |
| BTCUSDT | 2018-11-14 16:00 | -0.044 | -0.067 | -26 | no |
| BTCUSDT | 2019-04-02 04:00 | +0.074 | +0.112 | +36 | no |

## Largest confirmed and unconfirmed moves

| symbol | open time | log return | bitstamp log return | robust z | confirmed |
|---|---|---|---|---|---|
| XRPUSDT | 2023-07-13 15:00 | +0.221 | +0.220 | +87 | yes |
| XRPUSDT | 2023-07-13 17:00 | +0.196 | +0.199 | +78 | yes |
| XRPUSDT | 2023-08-17 21:00 | -0.161 | -0.158 | -53 | yes |
| BTCUSDT | 2023-08-17 21:00 | -0.053 | -0.046 | -48 | yes |
| BTCUSDT | 2018-10-15 06:00 | +0.101 | +0.047 | +47 | no |
| BTCUSDT | 2020-03-12 10:00 | -0.201 | -0.148 | -47 | yes |
| BTCUSDT | 2020-03-12 23:00 | -0.189 | -0.180 | -39 | yes |
| BTCUSDT | 2023-08-29 14:00 | +0.054 | +0.056 | +38 | yes |
| BTCUSDT | 2018-10-15 07:00 | -0.077 | -0.039 | -36 | yes |
| BTCUSDT | 2019-04-02 04:00 | +0.074 | +0.112 | +36 | no |
| XRPUSDT | 2019-08-14 17:00 | -0.110 | -0.108 | -34 | yes |
| BTCUSDT | 2019-09-24 18:00 | -0.094 | -0.093 | -33 | yes |
| BTCUSDT | 2020-03-13 02:00 | +0.160 | +0.204 | +33 | yes |
| XRPUSDT | 2024-04-13 20:00 | -0.131 | -0.134 | -30 | yes |
| BTCUSDT | 2023-01-12 17:00 | +0.038 | +0.038 | +30 | yes |
