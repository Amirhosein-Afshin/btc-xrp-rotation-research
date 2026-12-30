# Feature redundancy

Correlations of the columns with full history use 58,790 complete hours. Nothing was dropped automatically.

- Pairs above 0.95, the limit for review: 0.
- These 21 columns carry about as much variety as 11.4 independent ones.

## Pairs above 0.7

| feature a | feature b | correlation |
|---|---|---|
| btc_mvrv_zscore_365d | btc_trend_200d | +0.92 |
| relative_momentum_168h | residual_zscore_168h | -0.90 |
| downside_vol_spread_168h | rolling_beta_168h | -0.76 |
| vol_ratio_72h | downside_vol_spread_168h | +0.73 |

## Pairs above 0.7 including derivatives, from 2021-12

| feature a | feature b | correlation |
|---|---|---|
| btc_mvrv_zscore_365d | btc_trend_200d | +0.93 |
| relative_momentum_168h | residual_zscore_168h | -0.91 |
| downside_vol_spread_168h | rolling_beta_168h | -0.80 |
| vol_ratio_72h | downside_vol_spread_168h | +0.72 |
| xrp_trade_imbalance_24h | relative_order_flow_imbalance_24h | -0.70 |

## Variance inflation

| column | variance inflation |
|---|---|
| relative_drawdown_168h | 9.9 |
| relative_momentum_168h | 7.2 |
| btc_mvrv_zscore_365d | 6.9 |
| btc_trend_200d | 6.6 |
| downside_vol_spread_168h | 4.6 |
| vol_ratio_72h | 4.3 |
| rolling_beta_168h | 4.1 |
| residual_zscore_168h | 3.2 |
| rolling_correlation_168h | 2.8 |
| xrp_trade_imbalance_24h | 2.5 |
| relative_order_flow_imbalance_24h | 2.2 |
| btc_realized_vol_72h | 1.9 |
| relative_mvrv_zscore_365d | 1.8 |
| relative_trend_efficiency_168h | 1.7 |
| relative_momentum_24h | 1.5 |
| relative_volume_24h | 1.5 |
| btc_vol_percentile_365d | 1.5 |
| btc_log_return_24h | 1.3 |
| alt_market_momentum_168h | 1.2 |
| relative_active_address_growth_30d | 1.1 |
| relative_return_zscore_72h | 1.0 |

Values above about 10 make single coefficients of a linear model unreliable. Ridge regression tolerates this,
but its coefficients should then not be interpreted one by one.
