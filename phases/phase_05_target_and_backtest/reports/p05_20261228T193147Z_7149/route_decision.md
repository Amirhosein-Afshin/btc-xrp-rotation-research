# Trading route

**Decision: rotate through USDT.** The direct XRPBTC market is reported as a sensitivity.

The direct route looks cheaper on paper (15.5 against 27 bps), but the medians below show its market
becoming thin relative to a 10,000 XRP order, and one price tick reaching sizes above the assumed spread of
7 bps. Costs could therefore be higher than assumed exactly where they matter most.

| year | order share of xrpbtc hour | order share of xrpusdt hour | xrpbtc tick bps |
|---|---|---|---|
| 2018 | 0.51% | 0.53% | 1.4 |
| 2019 | 0.57% | 0.40% | 2.7 |
| 2020 | 0.50% | 0.16% | 4.1 |
| 2021 | 0.36% | 0.05% | 5.4 |
| 2022 | 1.00% | 0.09% | 5.6 |
| 2023 | 1.37% | 0.09% | 5.7 |
| 2024 | 1.74% | 0.08% | 10.9 |
| 2025 | 2.62% | 0.11% | 3.7 |

The choice was made before any model was fitted. A strategy that is profitable only on the direct route
does not count as profitable.
