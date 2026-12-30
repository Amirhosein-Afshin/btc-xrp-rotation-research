"""Phase 00: create the structure, validate the configuration and describe the project.

Idempotent. It creates missing directories and regenerates files marked "Generated";
it downloads nothing and trains nothing.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.config import (
    core_columns,
    label_span_bars,
    load_all,
    load_manifest,
    one_way_rotation_cost_bps,
    validate,
)
from src.utils.run_context import RunContext, installed_version, pinned_requirements

SRC_PACKAGES = {
    "data": "Download raw market data and record its provenance (Phase 02).",
    "preprocessing": "Clean, validate and synchronize raw data (Phase 03).",
    "features": "Backward-looking features with availability timestamps (Phase 04).",
    "targets": "Forward relative-return labels (Phase 05).",
    "portfolio": "Portfolio ledger and rotation engine (Phase 05).",
    "execution": "Executable prices, costs and exchange filters (Phase 05).",
    "models": "Benchmarks, tree models and neural networks (Phase 06).",
    "optimization": "Seeded random search over models and strategy (Phase 07).",
    "evaluation": "XRP-denominated metrics, benchmarks, gates and statistical tests (from Phase 05).",
    "visualization": "Charts built from stored outputs.",
    "reporting": "Phase and final reports built from stored outputs.",
}
OTHER_DIRS = [
    "data/raw", "data/interim", "data/processed", "data/external", "data/metadata",
    "models/trained", "models/checkpoints", "models/scalers", "models/metadata",
    "artifacts/plots", "artifacts/tables", "artifacts/reports",
    "tests/unit", "tests/integration", "tests/backtest", "tests/leakage",
    "notebooks/exploratory", "notebooks/research",
    "deployment/inference", "deployment/paper_trading",
    "experiments", "docs", "configs", "src/validation", "src/utils",
]  # fmt: skip
REQUIRED_FILES = [
    "README.md", "MASTER_RESEARCH_PLAN.md", "RESEARCH_LOG.md", "CHANGELOG.md",
    "requirements.txt", "pyproject.toml", ".gitignore", "run_phase.py", "deployment/README.md",
    *(f"configs/{n}_config.yaml" for n in ("project", "data", "feature", "model", "backtest", "optimization", "evaluation")),
    *(f"docs/{n}.md" for n in (
        "data_sources", "research_objectives", "literature_review", "research_hypotheses", "methodology",
        "feature_dictionary", "target_definition", "validation_protocol", "execution_model",
        "statistical_testing", "risk_disclosures")),
    "experiments/experiment_registry.csv", "experiments/experiment_template.yaml",
    "experiments/model_comparison.csv", "experiments/optimization_history.csv",
]  # fmt: skip

# Module diagram: position (column, row) and the modules each one feeds.
MODULES = {
    "data": ((0, 2), ["preprocessing"]),
    "preprocessing": ((1, 2), ["features", "targets"]),
    "features": ((2, 2), ["models"]),
    "targets": ((2, 1), ["models"]),
    "validation": ((2, 3), ["models"]),
    "models": ((3, 2), ["portfolio"]),
    "optimization": ((3, 3), ["models"]),
    "execution": ((3, 1), ["portfolio"]),
    "portfolio": ((4, 2), ["evaluation"]),
    "evaluation": ((5, 2), ["visualization", "reporting"]),
    "visualization": ((5, 1), ["reporting"]),
    "reporting": ((6, 2), []),
}
PHASE_POSITIONS = {
    0: (0, 1), 2: (1, 1), 3: (2, 1), 4: (3, 1), 5: (4, 1), 6: (5, 1),
    7: (5, 0), 8: (4, 0), 9: (3, 0), 11: (3, -1), 10: (2, 0), 1: (0, 0),
}  # fmt: skip


def create_structure(root: Path, manifest: list[dict]) -> None:
    dirs = [root / d for d in OTHER_DIRS]
    for spec in manifest:
        base = root / "phases" / spec["dir"]
        dirs += [base / k for k in ("code", "outputs", "reports", "figures", "logs")]
    for path in dirs:
        path.mkdir(parents=True, exist_ok=True)
        others = [p for p in path.iterdir() if p.name != ".gitkeep"]
        if not others:
            (path / ".gitkeep").touch()
    for name, purpose in SRC_PACKAGES.items():
        init = root / "src" / name / "__init__.py"
        init.parent.mkdir(parents=True, exist_ok=True)
        if not init.exists():
            init.write_text(f'"""{purpose}"""\n', encoding="utf-8")


def write_phase_plans(root: Path, manifest: list[dict]) -> None:
    for spec in manifest:
        deps = ", ".join(f"Phase {d:02d}" for d in spec["depends_on"]) or "none"
        lines = [
            f"# Phase {spec['id']:02d}: {spec['title']}", "",
            "Generated from `configs/phase_manifest.yaml`.", "",
            f"**Prerequisites:** {deps}", "",
        ]  # fmt: skip
        for heading, key in (("Inputs", "inputs"), ("Deliverables", "deliverables"), ("Done when", "done_when")):
            lines += [f"## {heading}", "", *(f"- {item}" for item in spec[key]), ""]
        lines += [
            "## Run", "", "Only after the user approves this phase:", "", "```bash",
            f'python run_phase.py --phase {spec["id"]} --approved-by NAME --approval-note "WHAT WAS APPROVED"',
            "```", "",
        ]  # fmt: skip
        (root / "phases" / spec["dir"] / "README.md").write_text("\n".join(lines), encoding="utf-8")


def tree(path: Path, prefix: str = "") -> list[str]:
    hidden = {"__pycache__", ".pytest_cache", ".DS_Store", ".gitkeep", ".venv", ".git"}
    entries = sorted(
        (p for p in path.iterdir() if p.name not in hidden), key=lambda p: (p.is_file(), p.name)
    )
    lines = []
    for i, entry in enumerate(entries):
        last = i == len(entries) - 1
        lines.append(f"{prefix}{'└── ' if last else '├── '}{entry.name}{'/' if entry.is_dir() else ''}")
        if entry.is_dir():
            lines += tree(entry, prefix + ("    " if last else "│   "))
    return lines


def draw(nodes: dict, edges: list[tuple], title: str, path: Path) -> None:
    """nodes maps a key to (label, (x, y)); edges between non-neighbours are curved."""
    columns = max(x for _, (x, _) in nodes.values()) + 1
    lowest = min(y for _, (_, y) in nodes.values())
    rows = max(y for _, (_, y) in nodes.values()) - lowest + 1
    fig, ax = plt.subplots(figsize=(2.3 * columns, 1.5 * rows + 1.2))
    boxes = {
        key: ax.text(
            x * 2.3, y * 1.5, label, ha="center", va="center", fontsize=10, zorder=3,
            bbox={"boxstyle": "round,pad=0.5", "facecolor": "#eef3fa", "edgecolor": "#33567f"},
        )
        for key, (label, (x, y)) in nodes.items()
    }  # fmt: skip
    for a, b in edges:
        (xa, ya), (xb, yb) = nodes[a][1], nodes[b][1]
        skips = ya == yb and abs(xa - xb) > 1
        ax.annotate(
            "", xy=(xb * 2.3, yb * 1.5), xytext=(xa * 2.3, ya * 1.5),
            arrowprops={
                "arrowstyle": "-|>", "color": "#555555",
                "patchA": boxes[a].get_bbox_patch(), "patchB": boxes[b].get_bbox_patch(),
                "connectionstyle": "arc3,rad=-0.35" if skips else "arc3",
            },
        )  # fmt: skip
    ax.set_xlim(-1.2, (columns - 1) * 2.3 + 1.2)
    ax.set_ylim(lowest * 1.5 - 0.8, (lowest + rows - 1) * 1.5 + 1.1)
    ax.set_title(title, loc="left", fontsize=13)
    ax.axis("off")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mermaid(nodes: dict, edges: list[tuple]) -> str:
    lines = ["```mermaid", "flowchart LR"]
    lines += [f'    n{key}["{label.replace(chr(10), " ")}"]' for key, (label, _) in nodes.items()]
    lines += [f"    n{a} --> n{b}" for a, b in edges]
    return "\n".join([*lines, "```"])


def write_diagrams(ctx: RunContext, manifest: list[dict]) -> None:
    short = {
        0: "Initialization", 1: "Literature", 2: "Data\nacquisition", 3: "Data quality",
        4: "Features", 5: "Target, splits\nand engine", 6: "Baselines\nGATE 1", 7: "LightGBM, TCN\nnested search",
        8: "Robustness\nGATE 2, freeze", 9: "Final test\n(once)", 10: "Final report", 11: "Forward test",
    }  # fmt: skip
    phase_nodes = {s["id"]: (f"{s['id']:02d}\n{short[s['id']]}", PHASE_POSITIONS[s["id"]]) for s in manifest}
    phase_edges = [(d, s["id"]) for s in manifest for d in s["depends_on"]]
    module_nodes = {name: (name, position) for name, (position, _) in MODULES.items()}
    module_edges = [(name, target) for name, (_, targets) in MODULES.items() for target in targets]
    draw(phase_nodes, phase_edges, "Phase dependencies", ctx.figures / "phase_dependencies.png")
    draw(module_nodes, module_edges, "Data flow between src modules", ctx.figures / "project_dependencies.png")
    text = "\n\n".join(
        [
            "# Dependency diagrams",
            "Generated by Phase 00.",
            "## Phases",
            mermaid(phase_nodes, phase_edges),
            "## Modules in `src/`",
            "`utils` is used by every module and is left out.",
            mermaid(module_nodes, module_edges),
        ]
    )
    (ctx.root / "docs" / "dependency_diagrams.md").write_text(text + "\n", encoding="utf-8")


def configuration_metrics(cfg: dict) -> dict:
    sample, splits = cfg["data"]["sample"], cfg["project"]["splits"]
    start, end = (datetime.fromisoformat(sample[k]) for k in ("start_utc", "end_utc"))
    test_start = start + (end - start) * splits["development_fraction"]
    one_way = one_way_rotation_cost_bps(cfg["backtest"])
    direct = one_way_rotation_cost_bps(cfg["backtest"], "direct")
    days = (end - start).days
    horizon_days = cfg["backtest"]["target"]["horizon_bars"] / 24  # base timeframe is 1h
    return {
        "sample_days": days,
        "hourly_bars_if_complete": days * 24,
        "provisional_test_start": test_start.isoformat(timespec="hours"),
        "independent_windows_development": int((test_start - start).days / horizon_days),
        "independent_windows_test": int((end - test_start).days / horizon_days),
        "one_way_rotation_cost_bps": one_way,
        "one_way_cost_direct_route_bps": direct,
        "round_trip_cost_bps": 2 * one_way,
        "label_span_bars": label_span_bars(cfg["backtest"]),
        "planned_search_trials": sum(cfg["optimization"]["search"]["trials"].values()),
        "features_defined": len(cfg["feature"]["features"]),
        "core_columns_used": core_columns(cfg["feature"]),
    }


def main(ctx: RunContext) -> None:
    root, manifest, cfg = ctx.root, load_manifest(), load_all()
    create_structure(root, manifest)
    write_phase_plans(root, manifest)
    if missing := [f for f in REQUIRED_FILES if not (root / f).is_file()]:
        raise FileNotFoundError(f"Required files are missing: {missing}")
    if errors := validate(cfg):
        raise ValueError(f"Configuration errors: {errors}")
    data_files = [p for p in (root / "data").rglob("*") if p.is_file() and p.name != ".gitkeep"]
    if data_files:
        ctx.logger.warning("data/ already holds %d files; this phase leaves them alone", len(data_files))

    write_diagrams(ctx, manifest)
    metrics = configuration_metrics(cfg)
    (ctx.outputs / "configuration_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    pins = pinned_requirements(root)
    rows = [(name, pin, installed_version(name)) for name, pin in pins.items()]
    not_installed = [n for n, _, have in rows if have is None]
    different = [n for n, pin, have in rows if have and have != pin]
    dependency_table = "\n".join(f"| {n} | {pin} | {have or 'not installed'} |" for n, pin, have in rows)
    (ctx.reports / "dependency_report.md").write_text(
        "# Dependency report\n\n| Package | Pinned | Found in the interpreter that ran Phase 00 |\n"
        f"|---|---|---|\n{dependency_table}\n",
        encoding="utf-8",
    )
    metric_table = "\n".join(f"| {k.replace('_', ' ')} | {v} |" for k, v in metrics.items())
    (ctx.reports / "configuration_overview.md").write_text(
        f"""# Configuration overview

| File | Controls |
|---|---|
| `project_config.yaml` | Capital, timeframe, seeds, partitions, nested walk-forward, forward test |
| `data_config.yaml` | Sample, sources, datasets, publication delays, quality limits |
| `feature_config.yaml` | Feature definitions and which ones version 1 uses |
| `model_config.yaml` | Model output and defaults of the three version 1 models |
| `backtest_config.yaml` | Target, costs of both routes, exchange filters, decision rule |
| `optimization_config.yaml` | Search budget and ranges |
| `evaluation_config.yaml` | Selection score, benchmarks, metrics and both gates |
| `phase_manifest.yaml` | Phase order, prerequisites, gates, deliverables, completion criteria |

## Derived values

| Quantity | Value |
|---|---|
{metric_table}

These values follow from the proposed settings. They are not market results.
""",
        encoding="utf-8",
    )
    (ctx.reports / "phase_report.md").write_text(
        f"""# Phase 00 report: architecture

## Architecture

- `run_phase.py` runs one approved phase. It refuses to start without approval, completed
  prerequisites, valid configs and code for that phase.
- Each phase has its own entry point, `phases/<phase>/code/run.py`; shared logic lives in `src/`.
- Outputs are written to a folder named after the run, so reruns never overwrite earlier results.
- Gates 1 and 2 stop the study early if the evidence is weak. Passing a failed gate needs a
  written reason, which is logged.
- `src/validation/partitions.py` refuses the test partition before the final test is claimed.
- Rerunning a phase marks every completed phase that depends on it as stale.
- `src/validation/final_test_lock.py` lets the final test start once, on a specification whose hash
  was fixed in Phase 08.
- Diagrams: `docs/dependency_diagrams.md` and this run's `figures/` folder.

## Actual observations

- All required files and directories exist, and the configs pass validation.
- Pinned packages not installed in this interpreter: {", ".join(not_installed) or "none"}.
- Installed at a different version from the pin: {", ".join(different) or "none"}.
- No dataset is stored in `data/` and no model was trained. Sources were sampled outside the
  project to check coverage; see `docs/data_sources.md`.

## Calculated metrics

See `configuration_overview.md`. One full rotation is assumed to cost
{metrics["one_way_rotation_cost_bps"]:g} bps, so a round trip costs {metrics["round_trip_cost_bps"]:g} bps. The direct route is assumed to
cost {metrics["one_way_cost_direct_route_bps"]:g} bps one way.

## Assumptions

Listed with their reasons in `docs/methodology.md`, under "Decisions".

## Hypotheses

H1 to H8 are untested. Their decision rules are in `docs/research_hypotheses.md`.

## Unavailable information

- Liquidation history: not available for the sample. Order book history starts in 2023 only.
- Exchange flows for XRP: not published in the free on-chain data.
- Historical spreads and the user's fee tier: assumed.

## Limitations and unresolved issues

- Contract tests for Phases 03 to 05 are skipped until those phases run.
- The approval check is a procedural control: it records what the operator enters and cannot
  verify who entered it.
- The folder is not a Git repository, so files are not version-controlled.

## Reproduction

```bash
python run_phase.py --phase 0 --approved-by NAME --approval-note "WHAT WAS APPROVED"
```
""",
        encoding="utf-8",
    )
    lines = [f"{root.name}/", *tree(root)]
    (ctx.outputs / "directory_tree.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ctx.logger.info("Structure verified: %d entries", len(lines) - 1)
