import json

import pytest

from src.validation.final_test_lock import (
    SPEC_FILE,
    FinalTestError,
    claim_final_test,
    freeze_specification,
)


def test_second_attempt_is_refused(tmp_path):
    freeze_specification(tmp_path, {"model": "x"})
    assert claim_final_test(tmp_path, "run1") == {"model": "x"}
    with pytest.raises(FinalTestError, match="already"):
        claim_final_test(tmp_path, "run2")
    with pytest.raises(FinalTestError, match="exploratory"):
        freeze_specification(tmp_path, {"model": "y"})


def test_unfrozen_or_edited_specification_is_refused(tmp_path):
    with pytest.raises(FinalTestError, match="Phase 08"):
        claim_final_test(tmp_path, "run1")
    freeze_specification(tmp_path, {"threshold": 0.55})
    path = tmp_path / SPEC_FILE
    payload = json.loads(path.read_text())
    payload["specification"]["threshold"] = 0.60
    path.write_text(json.dumps(payload))
    with pytest.raises(FinalTestError, match="changed"):
        claim_final_test(tmp_path, "run1")
