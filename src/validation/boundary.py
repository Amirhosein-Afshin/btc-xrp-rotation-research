"""The date that separates development from test. Written once and never moved."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

BOUNDARY_FILE = Path("data/metadata/partitions.json")


class BoundaryConflict(RuntimeError):
    """The configuration implies a different boundary from the one already written."""


def boundary_from_config(cfg: dict[str, Any]) -> pd.Timestamp:
    start, end = (pd.Timestamp(cfg["data"]["sample"][k]) for k in ("start_utc", "end_utc"))
    return (start + (end - start) * cfg["project"]["splits"]["development_fraction"]).floor("1h")


def fix_boundary(root: Path, cfg: dict[str, Any]) -> pd.Timestamp:
    """Write the boundary on first use; afterwards, insist that nothing has moved."""
    record = {
        "sample_start": cfg["data"]["sample"]["start_utc"],
        "test_start": boundary_from_config(cfg).isoformat(),
        "sample_end": cfg["data"]["sample"]["end_utc"],
    }
    path = root / BOUNDARY_FILE
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored != record:
            raise BoundaryConflict(f"Stored partitions {stored} differ from the configuration {record}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return pd.Timestamp(record["test_start"])
