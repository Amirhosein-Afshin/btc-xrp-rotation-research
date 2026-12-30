import pytest

from src.validation.final_test_lock import claim_final_test, freeze_specification
from src.validation.partitions import PartitionNotAllowed, assert_partition_allowed


def test_test_partition_opens_only_after_the_final_test_is_claimed(tmp_path):
    assert_partition_allowed("development", 6, tmp_path)
    with pytest.raises(PartitionNotAllowed, match="not been claimed"):
        assert_partition_allowed("test", 9, tmp_path)
    freeze_specification(tmp_path, {"model": "x"})
    claim_final_test(tmp_path, "run1")
    assert_partition_allowed("test", 9, tmp_path)
    with pytest.raises(PartitionNotAllowed, match="Phase 08"):
        assert_partition_allowed("test", 8, tmp_path)


def test_unknown_partition_is_refused(tmp_path):
    with pytest.raises(PartitionNotAllowed, match="Unknown"):
        assert_partition_allowed("tset", 9, tmp_path)
