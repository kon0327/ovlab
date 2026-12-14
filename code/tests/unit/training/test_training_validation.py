"""Loss-based snapshot selection across optimizer interruptions."""

import json

import pytest

from ovlab_policy_sdk.training_errors import TrainingRuntimeError
from ovlab_policy_sdk.training_validation import BestValidationWeights

torch = pytest.importorskip("torch")


def _selector(weights, metric="validation_loss"):
    return BestValidationWeights({"projection": weights}, metric=metric, every_steps=2, max_steps=5)


def _observe(selection, step, loss):
    row = {"optimizer_step": step}
    selection.parameters["projection"].detach().fill_(step)
    selection.observe(step, row, lambda: loss if loss is not None else pytest.fail("unexpected validation"))
    return row


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("metric", ["validation_loss", "validation_cross_entropy"])
def test_selection_resume_preserves_first_minimum_and_final_validation(tmp_path, metric):
    path = tmp_path / "metrics.jsonl"
    weights = torch.nn.Parameter(torch.zeros(2, 1))
    tracker = _selector(weights, metric)
    tracker.start(3.)
    rows = []
    for step, loss in enumerate([None, 2., None, 2., 1.], 1):
        rows.append(_observe(tracker, step, loss))
        _write(path, rows)
        resumed = _selector(weights, metric)
        rng = torch.get_rng_state()
        resumed.restore(path, step, best=tracker.best, initial=tracker.initial, last=tracker.last)
        assert torch.equal(torch.get_rng_state(), rng)
        assert resumed.best["step"] == [0, 2, 2, 2, 5][step - 1]
        assert torch.all(resumed.best["masters"]["projection"] == resumed.best["step"])
        tracker = resumed
    assert [row.get(metric) for row in rows] == [None, 2., None, 2., 1.]
    assert rows[0]["initial_" + metric] == 3.
    assert rows[-1]["best_" + metric] == 1.


def test_legacy_loss_history_can_resume_without_snapshot_hashes(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rows = [{"optimizer_step": 1}, {"optimizer_step": 2, "validation_loss": 1.}]
    _write(path, rows)
    selection = _selector(torch.ones(1))
    best = {"step": 0, "loss": 1., "masters": {"projection": torch.zeros(1)}}
    selection.restore(path, 2, best=best, initial=1., last=1.)
    rows.append(_observe(selection, 3, None))
    _write(path, rows)
    selection.restore(path, 3, best=best, initial=1., last=1.)
    assert rows[-1]["best_validation_step"] == 0


@pytest.mark.parametrize("mutation", [
    "missing", "step", "initial", "last", "cadence", "truncated", "nan", "wrong_minimum",
    "shape", "dtype", "inventory", "substituted_weights", "missing_hash", "partial_history", "nonfinite_weights",
])
def test_restore_rejects_invalid_validation_evidence(tmp_path, mutation):
    path = tmp_path / "metrics.jsonl"
    selection = _selector(torch.zeros(2))
    selection.start(2.)
    rows = [_observe(selection, 1, None), _observe(selection, 2, 1.)]
    best, initial, last = selection.best, selection.initial, selection.last
    saved = best["masters"]
    if mutation == "missing":
        best = None
    elif mutation == "step":
        best["step"] = 1
    elif mutation == "initial":
        initial = 3.
    elif mutation == "last":
        last = 0.
    elif mutation == "cadence":
        rows[0]["validation_loss"] = 2.
    elif mutation == "truncated":
        rows.pop()
    elif mutation == "nan":
        rows[-1]["validation_loss"] = float("nan")
    elif mutation == "wrong_minimum":
        best.update(step=0, loss=2.)
    elif mutation == "shape":
        saved["projection"] = torch.ones(3)
    elif mutation == "dtype":
        saved["projection"] = torch.ones(2).double()
    elif mutation == "inventory":
        saved.clear()
    elif mutation == "substituted_weights":
        saved["projection"].neg_()
    elif mutation == "missing_hash":
        del rows[-1]["best_validation_weights_sha256"]
    elif mutation == "partial_history":
        for row in rows:
            del row["best_validation_step"], row["best_validation_weights_sha256"]
    elif mutation == "nonfinite_weights":
        saved["projection"].fill_(float("inf"))
    _write(path, rows)
    with pytest.raises(TrainingRuntimeError, match="validation"):
        _selector(torch.zeros(2)).restore(path, 2, best=best, initial=initial, last=last)
