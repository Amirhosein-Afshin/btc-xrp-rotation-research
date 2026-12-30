"""Load and validate the YAML configuration."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_NAMES = ("project", "data", "feature", "model", "backtest", "optimization", "evaluation")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if not isinstance(content, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return content


def load_all(root: Path = ROOT) -> dict[str, dict[str, Any]]:
    return {n: load_yaml(root / "configs" / f"{n}_config.yaml") for n in CONFIG_NAMES}


def load_manifest(root: Path = ROOT) -> list[dict[str, Any]]:
    return load_yaml(root / "configs" / "phase_manifest.yaml")["phases"]


def label_span_bars(backtest: dict[str, Any], horizon: int | None = None) -> int:
    """Bars after the decision bar that a label depends on; also the minimum purge."""
    h = backtest["target"]["horizon_bars"] if horizon is None else horizon
    return h + backtest["execution"]["signal_delay_bars"]


def one_way_rotation_cost_bps(backtest: dict[str, Any], route: str | None = None) -> float:
    """First-order cost of one full rotation: the sum over the legs of the route."""
    execution = backtest["execution"]
    return sum(sum(leg.values()) for leg in execution["routes"][route or execution["route"]].values())


def input_columns(feature: dict[str, Any]) -> int:
    """Core columns, one per lookback, plus portfolio-state columns."""
    return sum(len(f["lookbacks"]) if f["role"] == "core" else f["role"] == "state" for f in feature["features"])


def validate(cfg: dict[str, dict[str, Any]]) -> list[str]:
    """Return every inconsistency found; an empty list means the configs agree."""
    errors: list[str] = []
    project, data, backtest = cfg["project"], cfg["data"], cfg["backtest"]

    def check(ok: bool, message: str) -> None:
        if not ok:
            errors.append(message)

    split = project["splits"]
    check(abs(sum(split.values()) - 1.0) < 1e-9, "split fractions must sum to 1")
    check(all(v > 0 for v in split.values()), "split fractions must be positive")
    check(project["capital"]["initial_xrp"] > 0, "initial_xrp must be positive")

    base = project["research"]["base_timeframe"]
    for timeframe in [base, *project["research"]["context_timeframes"]]:
        check(timeframe in data["timeframes"], f"timeframe {timeframe} is not acquired")

    start, end = (
        datetime.fromisoformat(data["sample"][k]) for k in ("start_utc", "end_utc")
    )
    check(
        all(d.utcoffset() is not None and not d.utcoffset() for d in (start, end)),
        "sample dates must be UTC",
    )
    check(start < end, "sample start must precede sample end")

    horizons = backtest["target"]["candidate_horizons"]
    check(backtest["target"]["horizon_bars"] in horizons, "horizon_bars must be a candidate")
    check(backtest["execution"]["signal_delay_bars"] >= 1, "signal_delay_bars must be >= 1")
    longest_span = label_span_bars(backtest, max(horizons))
    check(
        project["walk_forward"]["embargo_bars"] >= longest_span,
        f"embargo_bars must be at least {longest_span}",
    )

    for route, legs in backtest["execution"]["routes"].items():
        for asset, leg in legs.items():
            check(all(v >= 0 for v in leg.values()), f"{route}/{asset} costs must be non-negative")
    check(backtest["execution"]["route"] in backtest["execution"]["routes"], "route is not configured")
    rule = backtest["trading_rule"]
    check(rule["cost_multiple"] >= 1, "cost_multiple below 1 would accept trades that lose money")
    for name in ("buy_margin_bps", "sell_margin_bps"):
        check(rule[name] >= 0, f"{name} must be non-negative")

    features = cfg["feature"]["features"]
    check([f["id"] for f in features] == list(range(1, len(features) + 1)), "feature ids must be 1..n")
    check(len({f["name"] for f in features}) == len(features), "feature names must be unique")
    for f in features:
        dataset = data["datasets"].get(f["requires"])
        check(dataset is not None, f"{f['name']} requires an unknown dataset")
        check(f["group"] in cfg["feature"]["groups"], f"{f['name']} has an unknown group")
        if f["role"] == "core" and dataset is not None and dataset["required"]:
            check(
                datetime.fromisoformat(dataset["first_available"]).date() <= start.date(),
                f"core feature {f['name']} needs data from before the sample starts",
            )
    for group in cfg["feature"]["groups"]:
        used = any(f["group"] == group and f["role"] in ("core", "state") for f in features)
        check(used, f"group {group} has no input")
    limit = cfg["feature"]["policy"]["max_input_columns"]
    check(input_columns(cfg["feature"]) <= limit, f"more than {limit} input columns")
    check(
        data["availability"]["onchain"]["min_lag_hours"] >= 24,
        "on-chain values need a publication lag of at least 24 hours",
    )

    search = cfg["optimization"]["search"]
    check("test" not in search["allowed_partitions"], "optimization must never see the test partition")
    check(search["tune_on_horizon_bars"] in horizons, "tune_on_horizon_bars must be a candidate")
    check(set(search["trials"]) == set(cfg["model"]["models"]), "trials and models must match")
    check(
        {"hold_xrp", "hold_btc"} <= set(cfg["evaluation"]["gates"]["G2"]["criteria"]["beats"]),
        "Gate 2 must require beating both hold benchmarks",
    )
    return errors
