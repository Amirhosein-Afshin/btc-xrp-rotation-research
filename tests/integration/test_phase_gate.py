import pytest

from src.utils import phase_state as ps

MANIFEST = [
    {"id": 0, "dir": "p0", "title": "zero", "depends_on": []},
    {"id": 1, "dir": "p1", "title": "one", "depends_on": [0]},
    {"id": 2, "dir": "p2", "title": "two", "depends_on": [1]},
]


@pytest.fixture
def root(tmp_path):
    for name in ("p0", "p1"):
        code = tmp_path / "phases" / name / "code"
        code.mkdir(parents=True)
        (code / "run.py").touch()
    return tmp_path


def record(root, phase, status=ps.COMPLETE):
    ps.record_run(root, MANIFEST, phase, f"run{phase}", status, "user", "ok")


@pytest.mark.parametrize("approval", [(None, None), ("user", " "), ("", "ok")])
def test_approval_is_mandatory(root, approval):
    with pytest.raises(ps.PhaseNotAllowed, match="approval"):
        ps.check_allowed(root, MANIFEST, 0, *approval)


def test_prerequisites_and_code_are_mandatory(root):
    with pytest.raises(ps.PhaseNotAllowed, match="prerequisite phase 0 is not started"):
        ps.check_allowed(root, MANIFEST, 1, "user", "ok")
    record(root, 0, ps.FAILED)
    with pytest.raises(ps.PhaseNotAllowed, match="phase 0 is failed"):
        ps.check_allowed(root, MANIFEST, 1, "user", "ok")
    record(root, 0)
    assert ps.check_allowed(root, MANIFEST, 1, "user", "ok").name == "run.py"
    record(root, 1)
    with pytest.raises(ps.PhaseNotAllowed, match="not been written"):
        ps.check_allowed(root, MANIFEST, 2, "user", "ok")


def test_rerun_makes_downstream_stale(root):
    for phase in (0, 1, 2):
        record(root, phase)
    record(root, 0)
    state = ps.load_state(root)
    assert [ps.status_of(state, i) for i in (0, 1, 2)] == [ps.COMPLETE, ps.STALE, ps.STALE]
    assert len(state["runs"]) == 4
    assert (root / "RESEARCH_LOG.md").read_text().count("## ") == 4


GATED = [
    {"id": 0, "dir": "p0", "title": "gate", "depends_on": [], "produces_gate": "G"},
    {"id": 1, "dir": "p1", "title": "next", "depends_on": [0], "requires_gate": "G"},
    {"id": 2, "dir": "p0", "title": "report", "depends_on": [1], "waive_after_failed_gate": [1]},
]


def decide(root, passed):
    gate = {"passed": passed, "evidence": "e"}
    ps.record_run(root, GATED, 0, "r", ps.COMPLETE, "user", "ok", gate_result=gate)


def test_gate_must_pass_or_be_overridden_after_failing(root):
    record_args = (root, GATED, 1, "user", "ok")
    ps.record_run(root, GATED, 0, "r", ps.COMPLETE, "user", "ok")
    with pytest.raises(ps.PhaseNotAllowed, match="gate G is not evaluated"):
        ps.check_allowed(*record_args, "cannot override what was not evaluated")
    decide(root, False)
    with pytest.raises(ps.PhaseNotAllowed, match="gate G is failed"):
        ps.check_allowed(*record_args)
    assert ps.check_allowed(*record_args, "documented reason")
    decide(root, True)
    assert ps.check_allowed(*record_args)


def test_report_is_possible_after_a_failed_gate_only(root):
    decide(root, True)
    with pytest.raises(ps.PhaseNotAllowed, match="phase 1"):
        ps.check_allowed(root, GATED, 2, "user", "ok")
    decide(root, False)
    assert ps.check_allowed(root, GATED, 2, "user", "ok")


def test_rerunning_upstream_clears_the_gate(root):
    manifest = [
        {"id": 0, "dir": "p0", "title": "up", "depends_on": []},
        {"id": 1, "dir": "p1", "title": "gate", "depends_on": [0], "produces_gate": "G"},
    ]
    gate = {"passed": True, "evidence": "e"}
    ps.record_run(root, manifest, 1, "r", ps.COMPLETE, "user", "ok", gate_result=gate)
    assert ps.gate_of(ps.load_state(root), "G") == ps.GATE_PASSED
    ps.record_run(root, manifest, 0, "r", ps.COMPLETE, "user", "ok")
    assert ps.gate_of(ps.load_state(root), "G") == "not evaluated"
