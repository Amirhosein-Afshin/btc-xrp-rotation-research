"""Compute every feature column from tables that carry availability timestamps.

The same functions serve development now and the final test later. Rows are indexed by bar-open
time; the values of a row are known when that bar closes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features import relative as rel
from src.preprocessing.availability import asof_join
from src.utils.config import load_all

HOUR = pd.Timedelta(hours=1)
MARKET_FIELDS = ("open", "high", "low", "close", "volume", "taker_buy_volume")
SYMBOLS = {"btc": "BTCUSDT", "xrp": "XRPUSDT"}
EVENT_TABLES = ["onchain_btc", "onchain_xrp"] + [
    f"{kind}_{symbol}" for kind in ("funding", "premium", "open_interest") for symbol in SYMBOLS.values()
]


def bars_from_market(market: pd.DataFrame) -> pd.DataFrame:
    """BTC and XRP bars, plus the ETH close as a gauge of the wider altcoin market."""
    frame = market.set_index("open_time")
    columns = {f"{asset}_{f}": frame[f"{symbol}_{f}"] for asset, symbol in SYMBOLS.items() for f in MARKET_FIELDS}
    return pd.DataFrame(columns | {"eth_close": frame["ETHUSDT_close"]})


def column_specs(feature_config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every core column, such as relative_momentum_24h, with its name, lookback, group and source."""
    order = feature_config["groups"]
    chosen = sorted((f for f in feature_config["features"] if f["role"] == "core"), key=lambda f: order.index(f["group"]))
    return {
        f"{f['name']}_{n}{'d' if f.get('frequency') == 'daily' else 'h'}": {**f, "lookback": n}
        for f in chosen
        for n in f["lookbacks"]
    }


def full_history_columns(cfg: dict[str, Any]) -> list[str]:
    """Core columns whose source covers the whole sample. The others start later."""
    datasets = cfg["data"]["datasets"]
    return [c for c, spec in column_specs(cfg["feature"]).items() if datasets[spec["requires"]]["required"]]


def market_feature(name: str, n: int, bars: pd.DataFrame, parameters: dict[str, Any]) -> pd.Series:
    w = rel.Windows(parameters["min_window_coverage"])
    b, x = bars["btc_close"], bars["xrp_close"]
    match name:
        case "relative_momentum":
            return rel.log_change(b / x, n)
        case "relative_return_zscore":
            return rel.relative_return_zscore(b, x, n, w)
        case "relative_drawdown":
            return rel.relative_drawdown(b, x, n, w)
        case "btc_log_return":
            return rel.log_change(b, n)
        case "btc_realized_vol":
            return rel.realized_vol(b, n, w)
        case "downside_vol_spread":
            return rel.downside_vol(b, n, w) - rel.downside_vol(x, n, w)
        case "rolling_correlation":
            return rel.rolling_correlation(b, x, n, w)
        case "xrp_trade_imbalance":
            return rel.taker_imbalance(bars["xrp_volume"], bars["xrp_taker_buy_volume"], n, w)
        case "alt_market_momentum":
            return rel.log_change(bars["eth_close"] / b, n)
        case "relative_trend_efficiency":
            return rel.trend_efficiency(b, x, n, w)
        case "vol_ratio":
            return rel.vol_ratio(b, x, n, w)
        case "rolling_beta":
            return rel.rolling_beta(b, x, n, w)
        case "residual_zscore":
            return rel.residual_zscore(b, x, n, w)
        case "relative_volume":
            baseline = parameters["volume_baseline_bars"]
            return rel.relative_volume(bars["btc_volume"], bars["xrp_volume"], n, baseline, w)
        case "relative_order_flow_imbalance":
            return rel.taker_imbalance(
                bars["btc_volume"], bars["btc_taker_buy_volume"], n, w
            ) - rel.taker_imbalance(bars["xrp_volume"], bars["xrp_taker_buy_volume"], n, w)
    raise KeyError(f"No implementation for market feature {name}")


def daily_features(
    btc: pd.DataFrame, xrp: pd.DataFrame, wanted: dict[str, tuple[str, int]], parameters: dict[str, Any]
) -> pd.DataFrame:
    """Daily features. Each is available once every daily value it uses has been published."""
    w = rel.Windows(parameters["min_window_coverage"])
    fields = ["CapMVRVCur", "AdrActCnt", "PriceUSD", "available_at"]
    left, right = (t.set_index("time")[fields].add_suffix(end) for t, end in ((btc, "_b"), (xrp, "_x")))
    days = left.join(right, how="inner")
    # Days must be consecutive for a window of n rows to mean n days.
    days = days.sort_index().asfreq("1D")

    def zscore(series: pd.Series, n: int) -> pd.Series:
        return (series - w.over(series, n).mean()) / w.over(series, n).std()

    def smooth_log(addresses: pd.Series) -> pd.Series:
        return np.log(w.over(addresses.where(addresses > 0), parameters["address_smoothing_days"]).median())

    log_b, log_x = np.log(days["CapMVRVCur_b"]), np.log(days["CapMVRVCur_x"])
    price = days["PriceUSD_b"]
    result = pd.DataFrame(index=days.index)
    for column, (name, n) in wanted.items():
        match name:
            case "btc_mvrv_zscore":
                result[column] = zscore(log_b, n)
            case "relative_mvrv_zscore":
                result[column] = zscore(log_b - log_x, n)
            case "relative_active_address_growth":
                activity = smooth_log(days["AdrActCnt_b"]) - smooth_log(days["AdrActCnt_x"])
                result[column] = activity - activity.shift(n)
            case "btc_trend":
                result[column] = np.log(price / w.over(price, n).mean())
            case "btc_vol_percentile":
                volatility = rel.realized_vol(price, parameters["regime_vol_days"], w)
                result[column] = w.over(volatility, n).rank(pct=True)
            case _:
                raise KeyError(f"No implementation for daily feature {name}")
    # The running maximum also covers late values inside the window.
    result["available_at"] = days[["available_at_b", "available_at_x"]].max(axis=1).cummax()
    return result.rename_axis("time").reset_index()


def derivative_feature(
    name: str, n: int, moments: pd.DatetimeIndex, tables: dict[str, pd.DataFrame],
    parameters: dict[str, Any], max_age: dict[str, float],
) -> pd.Series:  # fmt: skip
    w = rel.Windows(parameters["min_window_coverage"])

    def known(table: str, field: str, age: str, symbol: str) -> pd.Series:
        return asof_join(moments, tables[f"{table}_{symbol}"], max_age[age])[field]

    btc, xrp = SYMBOLS["btc"], SYMBOLS["xrp"]
    match name:
        case "funding_spread":
            args = ("funding", "funding_rate", "funding_rate")
            return w.over(known(*args, btc) - known(*args, xrp), n).mean()
        case "futures_basis_spread":
            args = ("premium", "premium", "premium_index")
            return w.over(known(*args, btc) - known(*args, xrp), n).mean()
        case "relative_open_interest_change":
            args = ("open_interest", "open_interest", "open_interest")
            return rel.log_change(known(*args, btc), n) - rel.log_change(known(*args, xrp), n)
    raise KeyError(f"No implementation for derivatives feature {name}")


def compute_features(
    bars: pd.DataFrame, events: dict[str, pd.DataFrame] | None = None, cfg: dict[str, Any] | None = None
) -> pd.DataFrame:
    """All core columns, group by group. Without events, only those computed from hourly bars."""
    cfg = cfg or load_all()
    if not (bars.index.to_series().diff().dropna() == HOUR).all():
        raise ValueError("Bars must be on a complete hourly grid")
    parameters = cfg["feature"]["parameters"]
    specs = column_specs(cfg["feature"])
    max_age = cfg["data"]["availability"]["max_age_hours"]
    moments = pd.DatetimeIndex(bars.index + HOUR)
    if events is not None:
        daily = {c: (s["name"], s["lookback"]) for c, s in specs.items() if s.get("frequency") == "daily"}
        table = daily_features(events["onchain_btc"], events["onchain_xrp"], daily, parameters)
        joined = asof_join(moments, table, max_age["onchain"])

    result = pd.DataFrame(index=bars.index)
    for column, spec in specs.items():
        name, n = spec["name"], spec["lookback"]
        if spec["requires"] == "ohlcv":
            result[column] = market_feature(name, n, bars, parameters)
        elif events is None:
            continue
        elif spec.get("frequency") == "daily":
            result[column] = joined[column].to_numpy()
        else:
            result[column] = derivative_feature(name, n, moments, events, parameters, max_age).to_numpy()
    # A row without a bar has no decision to make, and infinite values are not information.
    result[bars["btc_close"].isna() | bars["xrp_close"].isna()] = np.nan
    return result.replace([np.inf, -np.inf], np.nan)
