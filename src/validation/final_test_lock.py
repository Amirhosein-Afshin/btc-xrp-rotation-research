"""Ensure the final test is attempted at most once, on a specification frozen beforehand."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.utils.run_context import utc_now

SPEC_FILE = Path("models/metadata/final_specification.json")
LOCK_FILE = Path("models/metadata/FINAL_TEST_USED.json")


class FinalTestError(RuntimeError):
    """The final test may not run."""


def freeze_specification(root: Path, specification: dict) -> str:
    """Called once, at the end of Phase 08."""
    if (root / LOCK_FILE).exists():
        raise FinalTestError("The final test has been used; a new specification is exploratory")
    body = json.dumps(specification, sort_keys=True)
    digest = hashlib.sha256(body.encode()).hexdigest()
    path = root / SPEC_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"sha256": digest, "frozen_at_utc": utc_now(), "specification": specification}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return digest


def claim_final_test(root: Path, run_id: str) -> dict:
    """Consume the single permitted attempt and return the frozen specification.

    The lock is taken before any test data is read, so a run that crashes still counts:
    its partial output may already have been seen.
    """
    path = root / SPEC_FILE
    if not path.exists():
        raise FinalTestError("No frozen specification; complete Phase 08 first")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    body = json.dumps(frozen["specification"], sort_keys=True)
    if hashlib.sha256(body.encode()).hexdigest() != frozen["sha256"]:
        raise FinalTestError("The specification changed after it was frozen")
    try:
        with (root / LOCK_FILE).open("x", encoding="utf-8") as handle:
            json.dump(
                {"run_id": run_id, "claimed_at_utc": utc_now(), "sha256": frozen["sha256"]},
                handle,
                indent=2,
            )
    except FileExistsError as exc:
        raise FinalTestError("The final test has already been run once") from exc
    return frozen["specification"]
