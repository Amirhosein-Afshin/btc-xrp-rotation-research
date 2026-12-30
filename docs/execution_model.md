# Execution model

Costs are assumptions unless marked as observed.

## Two routes

| Route | Legs | Assumed one-way cost |
|---|---|---|
| Through USDT (base case) | XRPUSDT and BTCUSDT | 27 bps |
| Direct | XRPBTC | 15.5 bps |

The direct route pays one fee instead of two. Its spread is wider, and at low XRP/BTC prices one tick is
already several basis points. Phase 05 chose the USDT route before any model was fitted, because the direct
market has become thin relative to a 10,000 XRP order. The direct route is reported as a sensitivity.

## One rotation from XRP to BTC, through USDT

With `P` the bar open, and `f`, `h` and `s` the fee, half-spread and slippage as fractions:

    USDT = XRP_sold * P_xrp * (1 - h_xrp - s_xrp) * (1 - f_xrp)
    BTC  = USDT * (1 - f_btc) / (P_btc * (1 + h_btc + s_btc))

The reverse rotation swaps the assets. Sales use the bid side and purchases the ask side.

## Trade size

Version 1 moves the whole balance each time, so a minimum trade size would never have any effect and is
not a parameter. Partial rotation is a separate experiment after Gate 2; the minimum change in
allocation becomes meaningful there.

## Avoiding double counting

- If real bid and ask prices are used, `h` is set to 0.
- Fees are taken from the proceeds and are not subtracted again from returns.
- Labels contain no costs. Costs enter through the hurdle, which only decides, and the portfolio engine,
  which actually charges them.

## Halts

Binance published no bar for 87 hours in 25 outages, and four more hours had no trades. No trade is executed in
those hours. A pending decision is taken again from fresh data at the next tradable hour, and an existing
position is simply held. Each backtest period ends with a conversion to XRP at its last tradable open.

## Exchange rules

Quantities are rounded down to the exchange step. The remainder stays in the ledger, so nothing is lost
or created. Orders below the exchange minimum are not placed. The filters were read on 2026-12-27 and
are applied to all history, although earlier values may have differed.

## Ledger

Each fill records decision time, execution time, route, side, quantities, prices, fee, spread cost,
slippage cost and balances before and after. After every step:

- balances are non-negative;
- balances before, plus the fill, equal balances after;
- XRP-equivalent wealth does not rise because of a trade;
- replaying the ledger from 10,000 XRP reproduces the final balances.

## Not modelled

Market impact beyond fixed slippage, exchange outages, stablecoin depegging, withdrawal limits and taxes.
Slippage in violent markets may be understated.
