#!/usr/bin/env python3
"""Run exactly one explicitly approved phase.

    python run_phase.py --status
    python run_phase.py --phase 1 --approved-by NAME --approval-note "what was approved"

A phase behind a failed gate also needs --override-gate "reason", which is logged.

There is deliberately no option to run several phases.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import traceback
from pathlib import Path

from src.utils import phase_state as ps
from src.utils.config import ROOT, load_all, load_manifest, validate
from src.utils.run_context import RunContext, create_context, set_seeds, write_provenance

FINAL_TEST_PHASE = 9
REQUIRED_REPORT_SECTIONS = (
    "Actual observations",
    "Calculated metrics",
    "Assumptions",
    "Hypotheses",
    "Unavailable information",
    "Limitations and unresolved issues",
    "Reproduction",
)


def run_tests(ctx: RunContext) -> bool:
    env = os.environ | {"RESEARCH_PHASE": str(ctx.phase)}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", f"--junitxml={ctx.outputs / 'unit_tests.xml'}"],
        cwd=ctx.root,
        env=env,
        capture_output=True,
        text=True,
    )
    (ctx.outputs / "unit_tests.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    lines = result.stdout.strip().splitlines()
    ctx.logger.info("Tests: %s", lines[-1] if lines else "no output")
    return result.returncode == 0


def missing_report_parts(ctx: RunContext) -> list[str]:
    report = ctx.reports / "phase_report.md"
    if not report.exists():
        return ["phase_report.md"]
    text = report.read_text(encoding="utf-8")
    return [s for s in REQUIRED_REPORT_SECTIONS if f"## {s}" not in text]


def write_summary(ctx: RunContext, title: str, status: str, detail: str) -> None:
    files = sorted(
        str(p.relative_to(ctx.root))
        for kind in ("outputs", "reports", "figures", "logs")
        for p in ctx.directory(kind).rglob("*")
        if p.is_file()
    )
    body = [f"# Phase {ctx.phase:02d} summary: {title}", "", f"- Run: `{ctx.run_id}`"]
    body += [f"- Status: **{status}**", f"- Seed: {ctx.seed}"]
    if detail:
        body.append(f"- Detail: {detail}")
    body += ["- Next: stop and wait for the user", "", "## Files", "", *(f"- `{f}`" for f in files), ""]
    (ctx.reports / "phase_summary.md").write_text("\n".join(body), encoding="utf-8")


def execute(
    phase: int, approved_by: str | None, approval_note: str | None, override_gate: str | None
) -> int:
    manifest = load_manifest()
    entry = ps.check_allowed(ROOT, manifest, phase, approved_by, approval_note, override_gate)
    configs = load_all()
    if errors := validate(configs):
        raise ps.PhaseNotAllowed("Invalid configuration: " + "; ".join(errors))

    spec = ps.find_phase(manifest, phase)
    seed = configs["project"]["reproducibility"]["global_seed"]
    ctx = create_context(ROOT, phase, ROOT / "phases" / spec["dir"], seed)
    ctx.logger.info("Phase %02d started, approved by %s", phase, approved_by)

    if override_gate:
        approval_note = f"{approval_note} [gate override: {override_gate}]"

    problems: list[str] = []
    gate_result = None
    try:
        write_provenance(ctx)
        set_seeds(seed)
        if phase == FINAL_TEST_PHASE:
            from src.validation.final_test_lock import claim_final_test

            claim_final_test(ROOT, ctx.run_id)
        module_spec = importlib.util.spec_from_file_location(f"phase_{phase:02d}_run", entry)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        result = module.main(ctx)
        if "produces_gate" in spec:
            gate_result = (result or {}).get("gate")
            if not gate_result or not {"passed", "evidence"} <= set(gate_result):
                problems.append(f"no decision was returned for gate {spec['produces_gate']}")
                gate_result = None
        if not run_tests(ctx):
            problems.append("tests failed; see outputs/unit_tests.txt")
        if missing := missing_report_parts(ctx):
            problems.append("phase report is missing: " + ", ".join(missing))
    except Exception as exc:  # recorded, reported and turned into a failed run
        ctx.logger.error("%s", traceback.format_exc())
        problems.append(f"{type(exc).__name__}: {exc}")

    status = ps.FAILED if problems else ps.COMPLETE
    detail = "; ".join(problems)
    ctx.logger.info("Phase %02d %s. %s", phase, status, detail)
    write_summary(ctx, spec["title"], status, detail)
    ps.record_run(ROOT, manifest, phase, ctx.run_id, status, approved_by, approval_note, detail, gate_result)
    print(f"\nPhase {phase:02d} {status}. Stopping here; no other phase will run.")
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--status", action="store_true", help="show phase status and exit")
    action.add_argument("--phase", type=int, help="the single phase to run")
    parser.add_argument("--approved-by")
    parser.add_argument("--approval-note")
    parser.add_argument("--override-gate", metavar="REASON")
    args = parser.parse_args()
    if args.status:
        print((ROOT / "PROJECT_STATUS.md").read_text(encoding="utf-8"))
        return 0
    try:
        return execute(args.phase, args.approved_by, args.approval_note, args.override_gate)
    except ps.PhaseNotAllowed as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
