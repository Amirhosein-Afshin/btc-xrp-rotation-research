"""Gate decisions, computed only from the criteria in the configuration."""

from __future__ import annotations

import numpy as np


def evaluate_g1(growth: dict[str, list[float]], percentile: dict[str, float], criteria: dict) -> dict:
    """At least one rule must meet every criterion. `growth` holds log XRP growth per outer fold."""
    table = []
    for name, folds in growth.items():
        checks = {
            "median": float(np.median(folds)) > criteria["median_fold_log_growth_above"],
            "positive_folds": sum(g > 0 for g in folds) >= criteria["min_positive_folds"],
            "random_timing": percentile[name] >= criteria["min_random_timing_percentile"],
        }
        table.append(
            {
                "rule": name, "median_log_growth": float(np.median(folds)),
                "positive_folds": sum(g > 0 for g in folds), "random_timing_percentile": percentile[name],
                **{f"meets_{k}": v for k, v in checks.items()}, "passes": all(checks.values()),
            }
        )  # fmt: skip
    evidence = "; ".join(
        f"{r['rule']}: median {r['median_log_growth']:+.3f}, {r['positive_folds']} positive folds, "
        f"random-timing percentile {r['random_timing_percentile']:.0f}"
        for r in table
    )
    return {"passed": any(r["passes"] for r in table), "evidence": evidence, "table": table}


def evaluate_g2(growth: float, benchmarks: dict[str, float], stressed: float, without_best: float,
                seeds: list[float], overfitting: float, trades: int, criteria: dict) -> dict:  # fmt: skip
    """The candidate must meet every criterion. Growth is summed over the outer folds."""
    rows = [
        (f"beats {name}", growth, f"above {benchmarks[name]:+.2f}", growth > benchmarks[name])
        for name in criteria["beats"]
    ]
    multiplier, best = criteria["profitable_at_cost_multiplier"], criteria["profitable_without_best_trades"]
    positive, needed = sum(g > 0 for g in seeds), criteria["min_positive_seeds"]
    limit = criteria["max_probability_of_overfitting"]
    rows += [
        (f"growth at {multiplier} times the costs", stressed, "above 0", stressed > 0),
        (f"growth without the {best} best trades", without_best, "above 0", without_best > 0),
        (f"seeds with positive growth, of {len(seeds)}", positive, f"at least {needed}", positive >= needed),
        ("probability of overfitting", overfitting, f"at most {limit}", overfitting <= limit),
        ("trades", trades, f"at least {criteria['min_trades']}", trades >= criteria["min_trades"]),
    ]
    table = [
        {"criterion": c, "value": round(float(v), 4), "required": r, "met": bool(m)} for c, v, r, m in rows
    ]
    failed = [r["criterion"] for r in table if not r["met"]]
    evidence = f"{len(table) - len(failed)} of {len(table)} criteria met"
    evidence += f"; not met: {', '.join(failed)}" if failed else ""
    return {"passed": not failed, "evidence": evidence, "table": table}
