# Feature dictionary

Status: the core and derivatives features were implemented in Phase 04. Reserve features are proposals only.

**Roles.** *Core*: an input of every model, 24 columns. *State*: describes our own position, 4 columns.
*Reserve*: defined but not computed in version 1.

| Group | Inputs |
|---|---|
| 1. Price action and momentum | 5 |
| 2. Risk and volatility | 3 |
| 3. Statistical relations and correlation | 3 |
| 4. Order flow and volume | 3 |
| 5. Futures and derivatives | 3 |
| 6. Market regime | 7 |
| 7. Portfolio state | 4 |

Futures columns begin in 2020 and 2021. Each has a flag that says whether the value is real, so models
receive 28 inputs plus 3 flags.

`B` and `X` are BTC and XRP closes, `r = log(B/X)`, `q` is the one-bar change in `r`, and `n` is the
lookback. Every window ends at the latest value available at bar `t`.

**Missing values:** a value needs at least 90% of its window (`min_window_coverage`). Gaps are not filled across, and no
substitute is created for an unavailable source. A daily on-chain value stays in use until the next one
is available; if it is more than 7 days old, the feature becomes missing.

**Trade imbalance (33 to 35):** estimated from taker-buy volume in exchange candles. This measures trades,
not changes in the order book.

**On-chain (41 to 46):** XRP's MVRV may not carry the same meaning as Bitcoin's. See `data_sources.md`.

| # | Feature | Group | Definition | Source | Available at | Interpretation | Leakage risk | Role | Lookback |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `btc_log_return` | 1 Price | log(B[t]/B[t-n]) | ohlcv | bar close | BTC trend | Low; bar must be closed | core | 24 h |
| 2 | `xrp_log_return` | 1 Price | log(X[t]/X[t-n]) | ohlcv | bar close | XRP trend | Low; bar must be closed | reserve | - |
| 3 | `relative_return` | 1 Price | btc_log_return - xrp_log_return, n = 1 | ohlcv | bar close | Latest relative move | Low; bar must be closed | reserve | - |
| 4 | `relative_momentum` | 1 Price | btc_log_return - xrp_log_return over n bars | ohlcv | bar close | Persistence of relative strength | Low; bar must be closed | core | 24 h, 168 h |
| 5 | `relative_momentum_acceleration` | 1 Price | momentum[t] - momentum[t-n] | ohlcv | bar close | Strengthening or fading trend | Low; bar must be closed | reserve | - |
| 6 | `btc_rsi` | 1 Price | RSI(B, n) | ohlcv | bar close | BTC overbought or oversold | Low; bar must be closed | reserve | - |
| 7 | `xrp_rsi` | 1 Price | RSI(X, n) | ohlcv | bar close | XRP overbought or oversold | Low; bar must be closed | reserve | - |
| 8 | `relative_rsi` | 1 Price | btc_rsi - xrp_rsi | ohlcv | bar close | Relative stretch | Low; bar must be closed | reserve | - |
| 9 | `relative_macd` | 1 Price | EMA_fast(r) - EMA_slow(r) | ohlcv | bar close | Relative trend change | Low; bar must be closed | reserve | - |
| 10 | `relative_ma_distance` | 1 Price | r[t] - SMA(r, n) | ohlcv | bar close | Distance from relative trend | Low; bar must be closed | reserve | - |
| 11 | `relative_return_zscore` | 1 Price | (q - mean(q, n)) / std(q, n) | ohlcv | bar close | Unusual relative move | Low; bar must be closed | core | 72 h |
| 12 | `relative_drawdown` | 1 Price | r[t] - max(r, n) | ohlcv | bar close | Fall from relative peak | Low; bar must be closed | core | 168 h |
| 13 | `relative_reversal` | 1 Price | -(r[t] - r[t-k]), short k | ohlcv | bar close | Short-term overreaction | Low; bar must be closed | reserve | - |
| 14 | `relative_breakout` | 1 Price | position of r[t] in the range of r[t-n..t-1] | ohlcv | bar close | Range breakout | Low; bar must be closed | reserve | - |
| 15 | `btc_realized_vol` | 2 Risk | std(1-bar BTC log returns, n) | ohlcv | bar close | BTC risk | Low; bar must be closed | core | 72 h |
| 16 | `xrp_realized_vol` | 2 Risk | std(1-bar XRP log returns, n) | ohlcv | bar close | XRP risk | Low; bar must be closed | reserve | - |
| 17 | `relative_vol` | 2 Risk | btc_realized_vol - xrp_realized_vol | ohlcv | bar close | Risk gap | Low; bar must be closed | reserve | - |
| 18 | `vol_ratio` | 2 Risk | log(btc_realized_vol / xrp_realized_vol) | ohlcv | bar close | Scale-free risk gap | Low; bar must be closed | core | 72 h |
| 19 | `downside_vol_spread` | 2 Risk | BTC downside deviation - XRP downside deviation | ohlcv | bar close | Asymmetric risk | Low; bar must be closed | core | 168 h |
| 20 | `relative_atr` | 2 Risk | ATR(B)/B - ATR(X)/X | ohlcv | bar close | Intrabar range gap | Low; bar must be closed | reserve | - |
| 21 | `vol_of_vol` | 2 Risk | std(realized volatility, n) | ohlcv | bar close | Unstable risk | Low; bar must be closed | reserve | - |
| 22 | `risk_adjusted_relative_momentum` | 2 Risk | relative_momentum / std(q, n) | ohlcv | bar close | Trend strength per unit of risk | Low; bar must be closed | reserve | - |
| 23 | `rolling_correlation` | 3 Relations | corr(BTC returns, XRP returns, n) | ohlcv | bar close | Strength of co-movement | Low; bar must be closed | core | 168 h |
| 24 | `rolling_beta` | 3 Relations | cov(XRP, BTC) / var(BTC), n | ohlcv | bar close | XRP sensitivity to BTC | Low; bar must be closed | core | 168 h |
| 25 | `beta_change` | 3 Relations | beta[t] - beta[t-n] | ohlcv | bar close | Changing sensitivity | Low; bar must be closed | reserve | - |
| 26 | `residual_return` | 3 Relations | XRP return - beta[t-1] * BTC return | ohlcv | bar close | XRP-specific move | Low; bar must be closed | reserve | - |
| 27 | `residual_zscore` | 3 Relations | sum of residuals over n / (std(residual, n) * sqrt(count)) | ohlcv | bar close | XRP-specific stretch | Low; bar must be closed | core | 168 h |
| 28 | `residual_vol` | 3 Relations | std(residual_return, n) | ohlcv | bar close | XRP-specific risk | Low; bar must be closed | reserve | - |
| 29 | `rolling_hedge_ratio` | 3 Relations | slope of log X on log B, n | ohlcv | bar close | Long-run relation in levels | Low; bar must be closed | reserve | - |
| 30 | `cointegration_statistic` | 3 Relations | rolling ADF statistic of that regression's residual | ohlcv | bar close | Mean-reversion strength | Low; bar must be closed | reserve | - |
| 31 | `relative_volume` | 4 Flow | log(BTC quote volume / its mean) - same for XRP | ohlcv | bar close | Relative attention | Low; bar must be closed | core | 24 h |
| 32 | `volume_surprise` | 4 Flow | z-score of log quote volume, per asset | ohlcv | bar close | Unusual activity | Low; bar must be closed | reserve | - |
| 33 | `btc_trade_imbalance` | 4 Flow | 2 * taker buy volume / volume - 1, BTC | ohlcv | bar close | BTC buying pressure | Low; bar must be closed | reserve | - |
| 34 | `xrp_trade_imbalance` | 4 Flow | 2 * taker buy volume / volume - 1, XRP | ohlcv | bar close | XRP buying pressure | Low; bar must be closed | core | 24 h |
| 35 | `relative_order_flow_imbalance` | 4 Flow | btc_trade_imbalance - xrp_trade_imbalance | ohlcv | bar close | Relative buying pressure | Low; bar must be closed | core | 24 h |
| 36 | `relative_bid_ask_spread` | 4 Flow | relative spread BTC - relative spread XRP | order_book | snapshot time | Relative liquidity cost | High; needs true historical snapshots | reserve | - |
| 37 | `relative_book_depth` | 4 Flow | log depth BTC / own mean - same for XRP | order_book | snapshot time | Relative liquidity | High; needs true historical snapshots | reserve | - |
| 38 | `funding_spread` | 5 Derivatives | BTC funding rate - XRP funding rate | funding_rate | settlement time | Relative leverage demand | Medium; use settlement time | core | 24 h |
| 39 | `relative_open_interest_change` | 5 Derivatives | change in log OI, BTC - XRP | open_interest | publication time | Relative new positioning | Medium; publication delay | core | 24 h |
| 40 | `futures_basis_spread` | 5 Derivatives | BTC basis - XRP basis | futures_basis | close of both bars | Relative futures premium | Medium; both prices must be simultaneous | core | 24 h |
| 41 | `btc_mvrv_zscore` | 6 Regime | z-score of log MVRV BTC over n days | onchain | day end + 24 h or later | BTC cheap or expensive against its holders' cost | High; revisions and delay | core | 365 d |
| 42 | `relative_mvrv_zscore` | 6 Regime | z-score of log(MVRV BTC / MVRV XRP) over n days | onchain | day end + 24 h or later | Relative valuation | High; revisions and delay | core | 365 d |
| 43 | `relative_active_address_growth` | 6 Regime | n-day change in log of the 7-day median active addresses, BTC - XRP | onchain | day end + 24 h or later | Relative network use | High; revisions and delay | core | 30 d |
| 44 | `btc_exchange_net_flow_zscore` | 6 Regime | z-score of (inflow - outflow) / supply over n days | onchain | day end + 24 h or later | Possible BTC selling pressure | High; history was rewritten in 2026 | reserve | - |
| 45 | `xrp_mvrv_zscore` | 6 Regime | z-score of log MVRV XRP over n days | onchain | day end + 24 h or later | XRP valuation | High; revisions and delay | reserve | - |
| 46 | `relative_transfer_growth` | 6 Regime | change in log transfer count, BTC - XRP | onchain | day end + 24 h or later | Relative network use | High; revisions and delay | reserve | - |
| 47 | `btc_trend` | 6 Regime | log(BTC daily price / its n-day mean) | onchain price | day end + 24 h or later | Bull or bear market | High; revisions and delay | core | 200 d |
| 48 | `btc_vol_percentile` | 6 Regime | rank of 30-day BTC volatility within the past n days | onchain price | day end + 24 h or later | Calm or stressed market | High; revisions and delay | core | 365 d |
| 49 | `alt_market_momentum` | 6 Regime | n-bar change in log(ETH/BTC) | ohlcv | bar close | Money moving to or from altcoins in general | Low; bar must be closed | core | 168 h |
| 50 | `relative_trend_efficiency` | 6 Regime | abs(sum of q) / sum of abs(q) over n | ohlcv | bar close | Trending or directionless ratio | Low; bar must be closed | core | 168 h |
| 51 | `holding_btc` | 7 Portfolio | 1 while BTC is held, else 0 | own trades | bar close | Current position | Low; past trades only | state | - |
| 52 | `time_since_trade` | 7 Portfolio | log(1 + bars since last trade), capped at 720 | own trades | bar close | Age of the position | Low; past trades only | state | - |
| 53 | `gain_since_entry` | 7 Portfolio | log gain of the asset held against the other since the last trade | own trades | bar close | Winning or losing position | Low; past trades only | state | - |
| 54 | `wealth_drawdown` | 7 Portfolio | log wealth in XRP minus its 720-bar maximum | own trades | bar close | Recent losses | Low; past trades only | state | - |
