import json
import random

import pytest

from ovlab_policy_sdk.training_errors import TrainingProfileError, TrainingRuntimeError
from ovlab_policy_sdk.training_milestones import TrainingMilestones, publish_milestone
from ovlab_policy_sdk.training_torch import isolated_training_rng


@pytest.mark.parametrize("exports", [[0], [1, 1], [3, 1], [4], [-1], [True], [2.5], "1,3", None])
def test_invalid_exports(exports):
    with pytest.raises(TrainingProfileError, match="milestones"):
        TrainingMilestones.from_options({"max_steps": 4}, {"milestones": exports})


@pytest.mark.parametrize("options", [
    {"validation_stride": 1}, {"validation_every_steps": 0}, {"validation_every_steps": 4},
    {"validation_every_steps": 1, "validation_stride": False}, {"validation_every_steps": 1.5},
])
def test_invalid_periodic_validation(options):
    with pytest.raises(TrainingProfileError, match="validation"):
        TrainingMilestones.from_options({"max_steps": 4, **options}, {})


def export(path, data=b"tensor"):
    path.mkdir()
    (path / "weights").write_bytes(data)


def test_restore_committed_prefix_and_replay_pending_export(tmp_path):
    events = TrainingMilestones.from_options(
        {"max_steps": 4, "validation_every_steps": 2, "validation_stride": 10}, {"milestones": [1, 3]})
    assert [i for i in range(5) if events.validate_at(i)] == [2]
    metrics = tmp_path / "metrics.jsonl"
    saved = publish_milestone(tmp_path, 1, export)
    rows = [{"optimizer_step": 1, "milestone": saved}, {"optimizer_step": 2, "validation": {"loss": .2}}]
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    pending = publish_milestone(tmp_path, 3, export)
    events.verify_history(tmp_path, 2)
    assert pending == publish_milestone(tmp_path, 3, export)
    with pytest.raises(TrainingRuntimeError, match="mismatch"):
        publish_milestone(tmp_path, 3, lambda p: export(p, b"other"))
    with pytest.raises(TrainingRuntimeError, match="missing"):
        events.verify_history(tmp_path, 3)
    metrics.write_text(json.dumps(rows[0]) + '\n{"optimizer_step":2}\n')
    with pytest.raises(TrainingRuntimeError, match="inconsistent"):
        events.verify_history(tmp_path, 2)
    (tmp_path / saved["path"] / "payload/weights").write_bytes(b"corrupt")
    with pytest.raises(TrainingRuntimeError, match="mismatch"):
        events.verify_history(tmp_path, 1)


def test_failure_never_publishes_invalid_or_incomplete_export(tmp_path):
    def broken(path):
        export(path)
        raise ValueError("interrupted")

    with pytest.raises(ValueError, match="interrupted"):
        publish_milestone(tmp_path, 1, broken)
    with pytest.raises(TrainingRuntimeError, match="empty"):
        publish_milestone(tmp_path, 1, lambda path: path.mkdir())
    with pytest.raises(TrainingRuntimeError, match="invalid"):
        publish_milestone(tmp_path, 1, lambda path: path.symlink_to(tmp_path))
    assert not list((tmp_path / "milestones").iterdir())


def test_validation_preserves_random_streams_on_error():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")

    def draw():
        return random.random(), np.random.random(), torch.rand(()).item()

    with isolated_training_rng():
        expected = draw()
    with pytest.raises(ValueError), isolated_training_rng():
        draw()
        raise ValueError
    assert draw() == expected
