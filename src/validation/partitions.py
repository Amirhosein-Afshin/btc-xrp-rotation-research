"""Refuse to load the test partition before the final test has been claimed."""

from __future__ import annotations

from pathlib import Path

from src.validation.final_test_lock import LOCK_FILE

DEVELOPMENT = "development"
TEST = "test"
FIRST_PHASE_WITH_TEST = 9


class PartitionNotAllowed(RuntimeError):
    """The requested partition may not be read now."""


def assert_partition_allowed(partition: str, phase: int, root: Path) -> None:
    """Every loader of features, labels or returns calls this first."""
    if partition == DEVELOPMENT:
        return
    if partition != TEST:
        raise PartitionNotAllowed(f"Unknown partition {partition!r}")
    if phase < FIRST_PHASE_WITH_TEST:
        raise PartitionNotAllowed(f"Phase {phase:02d} may not read the test partition")
    if not (root / LOCK_FILE).exists():
        raise PartitionNotAllowed("The final test has not been claimed")
