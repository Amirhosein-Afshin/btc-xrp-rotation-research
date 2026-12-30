"""Contract tests stay visible as skips until their phase is running or complete."""

import os

import pytest

from src.utils.config import ROOT
from src.utils.phase_state import COMPLETE, load_state, status_of


DATA_TESTS = {"test_processed_data.py", "test_labels_on_real_data.py", "test_real_features.py"}


def pytest_collection_modifyitems(items):
    state = load_state(ROOT)
    current = os.environ.get("RESEARCH_PHASE")
    has_data = any((ROOT / "data/processed").rglob("*.parquet"))
    for item in items:
        if not has_data and item.path.name in DATA_TESTS:
            item.add_marker(pytest.mark.skip(reason="needs the market data, which is not in the repository"))
        if marker := item.get_closest_marker("phase"):
            phase = marker.args[0]
            if str(phase) != current and status_of(state, phase) != COMPLETE:
                item.add_marker(pytest.mark.skip(reason=f"contract for Phase {phase:02d}, not run yet"))
