import os
from pathlib import Path
from stat import S_IMODE

import pytest

from ovlab_policy_sdk.training_errors import TrainingRuntimeError
from ovlab_policy_sdk.training_resume import TrainingRecovery, recovery_lock


def test_recovery_keeps_last_committed_state_and_rejects_mismatches(tmp_path):
    (tmp_path / "metrics.jsonl").touch()
    recovery = TrainingRecovery(tmp_path, {"plugin": "one"}, every_steps=1, keep=2)

    def write(path: Path):
        path.write_text("state")

    with recovery_lock(tmp_path):
        with pytest.raises(TrainingRuntimeError, match="another recovery process"):
            with recovery_lock(tmp_path):
                pytest.fail("both recovery workers obtained the same lock")
        for step in range(1, 4):
            recovery.checkpoint(step, write)
        assert sorted(path.name for path in recovery.root.glob("*.state")) == ["step-2.state", "step-3.state"]

        def partial_write(path: Path):
            path.write_text("partial")
            raise RuntimeError("write failure")

        with pytest.raises(RuntimeError, match="write failure"):
            recovery.checkpoint(4, partial_write)
        assert recovery.restore().step == 3
        changed = TrainingRecovery(tmp_path, {"plugin": "two"}, every_steps=1)
        with pytest.raises(TrainingRuntimeError, match=r"contract changed \(plugin\)"):
            changed.restore()
        recovery.point.path.write_text("corrupt")
        with pytest.raises(TrainingRuntimeError, match="SHA-256 mismatch"):
            recovery.restore()


def test_host_prepares_group_writable_recovery_directory_for_container(tmp_path):
    previous = os.umask(0o022)
    try:
        with recovery_lock(tmp_path, deployment=True):
            assert S_IMODE((tmp_path / "recovery").stat().st_mode) == 0o2770
    finally:
        os.umask(previous)


def test_recovery_rejects_same_length_corruption_in_committed_metrics(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_bytes(b'{"step":1}\n')
    recovery = TrainingRecovery(tmp_path, {"plugin": "one"}, every_steps=1)
    with recovery_lock(tmp_path):
        recovery.checkpoint(1, lambda path: path.write_bytes(b"step 1"))
        metrics.write_bytes(b'{"step":2}\npartial')
        with pytest.raises(TrainingRuntimeError, match="committed training metrics SHA-256 mismatch"):
            recovery.restore()
        assert metrics.read_bytes() == b'{"step":2}\npartial'


def test_recovery_accepts_torch_state_written_to_the_supplied_path(tmp_path):
    torch = pytest.importorskip("torch")
    (tmp_path / "metrics.jsonl").touch()
    expected = torch.arange(3)
    with recovery_lock(tmp_path):
        recovery = TrainingRecovery(tmp_path, {"plugin": "torch"}, every_steps=1)
        recovery.checkpoint(1, lambda path: torch.save({"weights": expected}, path))
        restored = recovery.restore()
    assert torch.equal(torch.load(restored.path, weights_only=True)["weights"], expected)
