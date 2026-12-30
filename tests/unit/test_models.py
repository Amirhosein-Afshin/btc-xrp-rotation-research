import multiprocessing as mp
import os
import signal

from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.checkpoint import TrialStore, atomic_write
from src.models.inputs import InputPreparer, usable_rows
from src.models.isolated import map_isolated
from src.models.tcn import TCNModel
from src.optimization.trials import planned_trials
from src.utils.config import load_all
from model_helpers import fit_and_compare, toy

TCN = {
    "sequence_length": 12, "conv_layers": 2, "channels": 8, "kernel_size": 3, "dropout": 0.1,
    "learning_rate": 0.005, "weight_decay": 1e-4, "batch_size": 128,
}  # fmt: skip
TRAINING = load_all()["model"]["neural_training"] | {"device": "cpu", "max_epochs": 6}
PARAMETERS = {
    "linear": {"alpha": 1.0},
    "lightgbm": {"n_estimators": 60, "max_depth": 3, "learning_rate": 0.1, "min_child_samples": 20},
    "tcn": TCN,
}


@pytest.mark.parametrize("name", ["linear", "lightgbm", "tcn"])
def test_each_model_learns_a_planted_signal_and_its_step_form_agrees(name):
    arguments = (name, PARAMETERS[name], TRAINING | {"max_epochs": 25})
    if name == "lightgbm":
        [(batch, single, truth)] = map_isolated(fit_and_compare, [arguments], workers=1)
    else:
        batch, single, truth = fit_and_compare(*arguments)
    assert np.corrcoef(batch, truth)[0, 1] > 0.8
    assert single == pytest.approx(batch[:40], abs=1e-6)


@pytest.mark.parametrize("error", [BrokenProcessPool("worker died"), RuntimeError("MPS backend out of memory")])
def test_failures_of_the_computer_are_not_stored_as_results(tmp_path, error):
    store = TrialStore(tmp_path)

    def fail():
        raise error

    with pytest.raises(type(error)):
        store.run({"trial": 1}, fail)
    assert store.run({"trial": 1}, lambda: {"value": 2}) == {"status": "complete", "value": 2}


def test_lightgbm_refuses_to_run_beside_pytorch():
    with pytest.raises(ImportError, match="isolated"):
        fit_and_compare("lightgbm", PARAMETERS["lightgbm"], TRAINING)


def test_network_cannot_see_later_hours():
    data = toy()
    model = TCNModel(TCN, TRAINING | {"max_epochs": 1}, 1).fit(data)
    changed = data.inputs.copy()
    changed[901:] = 99
    rows, state = np.array([900]), data.states[0, [900]]
    assert model.predict(changed, rows, state) == model.predict(data.inputs, rows, state)


def _train_and_die(path, epoch):
    def stop(done):
        if done == epoch:
            os.kill(os.getpid(), signal.SIGKILL)

    TCNModel(TCN, TRAINING, 1).fit(toy(), checkpoint=path, on_epoch=stop)


def test_killed_training_resumes_to_the_identical_model(tmp_path):
    path = tmp_path / "model.pt"
    process = mp.get_context("spawn").Process(target=_train_and_die, args=(path, 3))
    process.start()
    process.join(60)
    assert process.exitcode == -signal.SIGKILL and path.exists()
    epochs = []
    resumed = TCNModel(TCN, TRAINING, 1).fit(toy(), checkpoint=path, on_epoch=epochs.append)
    straight = TCNModel(TCN, TRAINING, 1).fit(toy())
    assert epochs[0] == 4
    assert resumed.history == straight.history
    for a, b in zip(resumed.network.state_dict().values(), straight.network.state_dict().values()):
        assert torch.equal(a, b)


def test_checkpoint_of_another_task_is_ignored(tmp_path):
    path, epochs = tmp_path / "model.pt", []
    TCNModel(TCN, TRAINING | {"max_epochs": 2}, 1).fit(toy(), checkpoint=path)
    TCNModel(TCN, TRAINING | {"max_epochs": 2}, 2).fit(toy(), checkpoint=path, on_epoch=epochs.append)
    assert epochs == [1, 2]


def test_interrupted_save_keeps_the_previous_file(tmp_path):
    path = tmp_path / "x"
    atomic_write(path, lambda h: h.write(b"old"))

    def broken(handle):
        handle.write(b"ne")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        atomic_write(path, broken)
    assert path.read_bytes() == b"old" and len(list(tmp_path.iterdir())) == 1


def test_finished_trials_are_not_repeated_and_failures_are_kept(tmp_path):
    store, calls = TrialStore(tmp_path), []

    def work():
        calls.append(1)
        return {"score": 1.5}

    def fails():
        raise ArithmeticError("diverged")

    first = store.run({"trial": 1}, work)
    assert store.run({"trial": 1}, work) == first == {"status": "complete", "score": 1.5} and len(calls) == 1
    assert TrialStore(tmp_path).run({"trial": 2}, fails)["status"] == "failed"
    assert store.get({"trial": 2})["error"] == "ArithmeticError: diverged"


def features_with_late_column(n=100, start=60):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(5, 2, n), "late": rng.normal(size=n)})
    frame.loc[: start - 1, "late"] = np.nan
    return frame


def test_preparation_uses_training_rows_only():
    frame, states = features_with_late_column(), np.random.default_rng(1).normal(size=(2, 100, 4))
    preparer = InputPreparer(["late"], 0.25, 8.0).fit(frame, np.arange(80), states)
    before = preparer.transform(frame)[:80]
    frame.loc[80:] *= 50
    again = InputPreparer(["late"], 0.25, 8.0).fit(frame, np.arange(80), states)
    assert np.array_equal(before, again.transform(frame)[:80])
    assert np.median(before[:, 0]) == pytest.approx(0, abs=1e-6)
    assert before[:60, 2].sum() == 0 and before[60:, 2].all()


def test_rare_late_column_is_neutral_in_the_whole_fold():
    frame, states = features_with_late_column(start=70), np.zeros((1, 100, 4))
    preparer = InputPreparer(["late"], 0.25, 8.0).fit(frame, np.arange(80), states)
    assert preparer.unused == ["late"]
    assert (preparer.transform(frame)[:, 1:] == 0).all()


def test_usable_rows_need_label_and_required_columns():
    frame = features_with_late_column()
    frame.loc[12, "a"] = np.nan
    target = pd.Series(1.0, index=frame.index)
    target[15] = np.nan
    assert usable_rows(range(10, 18), frame, target, ["a"]).tolist() == [10, 11, 13, 14, 16, 17]


def test_trials_are_fixed_in_advance_and_match_the_budget():
    cfg = load_all()["optimization"]
    for model, count in cfg["search"]["trials"].items():
        plan = planned_trials(cfg, model, 7)
        assert len(plan) == count and plan == planned_trials(cfg, model, 7)
        assert set(plan[0]["parameters"]) == set(cfg["spaces"][model])
    assert planned_trials(cfg, "tcn", 7) != planned_trials(cfg, "tcn", 8)
