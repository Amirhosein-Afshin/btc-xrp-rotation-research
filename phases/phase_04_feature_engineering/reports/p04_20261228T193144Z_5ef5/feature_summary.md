# Feature summary

`extreme share` is the share of hours more than 10 interquartile ranges from the median.

| column | group | first value | missing since first | p01 | median | p99 | extreme share | autocorrelation 24h |
|---|---|---|---|---|---|---|---|---|
| btc_log_return_24h | price_momentum | 2018-06-01 | 0.29% | -0.101 | +0.000849 | +0.0946 | 0.02% | -0.04 |
| relative_momentum_24h | price_momentum | 2018-06-01 | 0.29% | -0.15 | +0.00306 | +0.102 | 0.31% | +0.03 |
| relative_momentum_168h | price_momentum | 2018-06-01 | 0.29% | -0.494 | +0.0157 | +0.256 | 0.10% | +0.88 |
| relative_return_zscore_72h | price_momentum | 2018-06-01 | 0.72% | -3.07 | +0.0101 | +2.73 | 0.00% | +0.01 |
| relative_drawdown_168h | price_momentum | 2018-06-01 | 0.15% | -0.524 | -0.0317 | +0 | 0.44% | +0.89 |
| btc_realized_vol_72h | risk_volatility | 2018-06-01 | 0.69% | +0.00165 | +0.00537 | +0.0179 | 0.12% | +0.89 |
| vol_ratio_72h | risk_volatility | 2018-06-01 | 0.69% | -1.7 | -0.319 | +0.462 | 0.00% | +0.86 |
| downside_vol_spread_168h | risk_volatility | 2018-06-01 | 0.15% | -0.0156 | -0.00162 | +0.00223 | 0.04% | +0.95 |
| rolling_correlation_168h | statistical_relations | 2018-06-01 | 0.15% | +0.228 | +0.69 | +0.915 | 0.00% | +0.93 |
| rolling_beta_168h | statistical_relations | 2018-06-01 | 0.15% | +0.348 | +0.952 | +2.52 | 0.00% | +0.94 |
| residual_zscore_168h | statistical_relations | 2018-06-01 | 0.15% | -2.36 | -0.216 | +2.05 | 0.00% | +0.85 |
| relative_volume_24h | order_flow_volume | 2018-06-01 | 0.57% | -0.956 | +0.0437 | +0.691 | 0.00% | +0.45 |
| xrp_trade_imbalance_24h | order_flow_volume | 2018-06-01 | 0.57% | -0.114 | -0.00782 | +0.201 | 0.00% | +0.60 |
| relative_order_flow_imbalance_24h | order_flow_volume | 2018-06-01 | 0.57% | -0.172 | -0.00035 | +0.124 | 0.00% | +0.43 |
| funding_spread_24h | derivatives | 2020-01-07 | 0.07% | -0.000904 | -2.24e-06 | +0.000371 | 1.27% | +0.57 |
| relative_open_interest_change_24h | derivatives | 2021-12-02 | 0.07% | -0.211 | +0.00158 | +0.174 | 0.00% | -0.12 |
| futures_basis_spread_24h | derivatives | 2020-01-07 | 0.74% | -0.00112 | -6.35e-05 | +0.000643 | 0.07% | +0.45 |
| btc_mvrv_zscore_365d | market_regime | 2018-06-01 | 0.36% | -2.5 | +0.205 | +2.68 | 0.00% | +0.99 |
| relative_mvrv_zscore_365d | market_regime | 2018-06-01 | 0.36% | -3.92 | +0.217 | +2.53 | 0.00% | +0.99 |
| relative_active_address_growth_30d | market_regime | 2018-06-01 | 0.36% | -1.5 | +0.00341 | +1.22 | 0.00% | +0.93 |
| btc_trend_200d | market_regime | 2018-06-01 | 0.36% | -0.611 | +0.0727 | +0.886 | 0.00% | +0.99 |
| btc_vol_percentile_365d | market_regime | 2018-06-01 | 0.36% | +0.00274 | +0.43 | +1 | 0.00% | +0.98 |
| alt_market_momentum_168h | market_regime | 2018-06-01 | 0.29% | -0.164 | -0.00784 | +0.205 | 0.00% | +0.87 |
| relative_trend_efficiency_168h | market_regime | 2018-06-01 | 0.15% | +0.0013 | +0.0683 | +0.284 | 0.00% | +0.70 |
