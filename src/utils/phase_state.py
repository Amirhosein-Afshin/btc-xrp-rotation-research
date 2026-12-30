"""Machine-readable phase state, prerequisites and the generated status page."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.run_context import utc_now

STATE_FILE = Path("experiments/phase_state.json")
NOT_STARTED = "not started"
COMPLETE = "complete"
FAILED = "failed"
GATE_PASSED = "passed"
GATE_FAILED = "failed"
STALE = "stale"  # an upstream phase was re-run after this one finished


class PhaseNotAllowed(RuntimeError):
    """The requested phase may not run now."""


def load_state(root: Path) -> dict[str, Any]:
    path = root / STATE_FILE
    if not path.exists():
        return {"phases": {}, "gates": {}, "runs": []}
    return json.loads(path.read_text(encoding="utf-8"))


def status_of(state: dict[str, Any], phase: int) -> str:
    return state["phases"].get(str(phase), {}).get("status", NOT_STARTED)


def gate_of(state: dict[str, Any], gate: str) -> str:
    return state.get("gates", {}).get(gate, {}).get("result", "not evaluated")


def unmet_dependencies(state: dict[str, Any], spec: dict[str, Any]) -> list[int]:
    """Prerequisites still missing. A failed gate waives the phases it made unreachable."""
    gates = state.get("gates", {}).values()
    stopped = any(g["result"] == GATE_FAILED for g in gates)
    waived = spec.get("waive_after_failed_gate", []) if stopped else []
    return [d for d in spec["depends_on"] if status_of(state, d) != COMPLETE and d not in waived]


def find_phase(manifest: list[dict[str, Any]], phase: int) -> dict[str, Any]:
    for spec in manifest:
        if spec["id"] == phase:
            return spec
    raise PhaseNotAllowed(f"Phase {phase} does not exist")


def check_allowed(
    root: Path,
    manifest: list[dict[str, Any]],
    phase: int,
    approved_by: str | None,
    approval_note: str | None,
    override_gate: str | None = None,
) -> Path:
    """Return the phase entry point, or raise with every reason it may not run."""
    spec = find_phase(manifest, phase)
    state = load_state(root)
    problems = []
    if not (approved_by or "").strip() or not (approval_note or "").strip():
        problems.append("explicit approval is missing (--approved-by and --approval-note)")
    for dep in unmet_dependencies(state, spec):
        problems.append(f"prerequisite phase {dep} is {status_of(state, dep)}")
    if gate := spec.get("requires_gate"):
        result = gate_of(state, gate)
        # Only a failed gate can be overridden; one that was never evaluated cannot.
        overridden = result == GATE_FAILED and (override_gate or "").strip()
        if result != GATE_PASSED and not overridden:
            problems.append(f"gate {gate} is {result}")
    entry = root / "phases" / spec["dir"] / "code" / "run.py"
    if not entry.exists():
        problems.append(f"{entry.relative_to(root)} has not been written yet")
    if problems:
        raise PhaseNotAllowed(f"Phase {phase} refused: " + "; ".join(problems))
    return entry


def descendants(manifest: list[dict[str, Any]], phase: int) -> set[int]:
    found: set[int] = set()
    frontier = {phase}
    while frontier:
        frontier = {s["id"] for s in manifest if frontier & set(s["depends_on"])} - found
        found |= frontier
    return found


def record_run(
    root: Path,
    manifest: list[dict[str, Any]],
    phase: int,
    run_id: str,
    status: str,
    approved_by: str,
    approval_note: str,
    detail: str = "",
    gate_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state = load_state(root)
    gates = state.setdefault("gates", {})
    finished = utc_now()
    state["phases"][str(phase)] = {"status": status, "run_id": run_id, "finished_at_utc": finished}
    for child in descendants(manifest, phase):
        if status_of(state, child) == COMPLETE:
            state["phases"][str(child)]["status"] = STALE
        # A gate decided on superseded inputs has to be evaluated again.
        gates.pop(find_phase(manifest, child).get("produces_gate"), None)
    if gate := find_phase(manifest, phase).get("produces_gate"):
        gates.pop(gate, None)
        if status == COMPLETE and gate_result is not None:
            gates[gate] = {
                "result": GATE_PASSED if gate_result["passed"] else GATE_FAILED,
                "evidence": gate_result["evidence"],
                "run_id": run_id,
            }
    state["runs"].append(
        {
            "run_id": run_id,
            "phase": phase,
            "status": status,
            "finished_at_utc": finished,
            "approved_by": approved_by,
            "approval_note": approval_note,
            "detail": detail,
        }
    )
    path = root / STATE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    write_status_page(root, manifest, state)
    append_log(root, state["runs"][-1])
    return state


def write_status_page(root: Path, manifest: list[dict[str, Any]], state: dict[str, Any]) -> None:
    rows = []
    for spec in manifest:
        entry = state["phases"].get(str(spec["id"]), {})
        rows.append(
            f"| {spec['id']:02d} | {spec['title']} | {entry.get('status', NOT_STARTED)} "
            f"| {entry.get('run_id', '')} | {entry.get('finished_at_utc', '')} |"
        )
    ready = [
        s["id"]
        for s in manifest
        if status_of(state, s["id"]) != COMPLETE
        and not unmet_dependencies(state, s)
        and ("requires_gate" not in s or gate_of(state, s["requires_gate"]) == GATE_PASSED)
    ]
    text = "\n".join(
        [
            "# Project status",
            "",
            "Generated by `run_phase.py` from `experiments/phase_state.json`. Do not edit by hand.",
            "",
            "| Phase | Title | Status | Latest run | Finished (UTC) |",
            "|---|---|---|---|---|",
            *rows,
            "",
            "| Gate | Decided in | Result | Evidence |",
            "|---|---|---|---|",
            *(
                f"| {s['produces_gate']} | Phase {s['id']:02d} | {gate_of(state, s['produces_gate'])} "
                f"| {state.get('gates', {}).get(s['produces_gate'], {}).get('evidence', '')} |"
                for s in manifest
                if "produces_gate" in s
            ),
            "",
            "**Prerequisites met, waiting for user approval:** "
            + (", ".join(f"Phase {i:02d}" for i in ready) or "none"),
            "",
            "Decisions and their status are listed in `docs/methodology.md`.",
            "",
        ]
    )
    (root / "PROJECT_STATUS.md").write_text(text, encoding="utf-8")


def append_log(root: Path, run: dict[str, Any]) -> None:
    path = root / "RESEARCH_LOG.md"
    entry = (
        f"\n## {run['finished_at_utc']} - Phase {run['phase']:02d} {run['status']}\n\n"
        f"- Run: `{run['run_id']}`\n"
        f"- Approved by: {run['approved_by']}\n"
        f"- Approval note: {run['approval_note']}\n"
    )
    if run["detail"]:
        entry += f"- Detail: {run['detail']}\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(entry)
