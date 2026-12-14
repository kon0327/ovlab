import os
from pathlib import Path
from stat import S_IMODE

import pytest

from ovlab_policy_sdk.training_errors import TrainingProfileError, TrainingRuntimeError
from ovlab_policy_sdk.training_resume import (
    TrainingRecovery, periodic_recovery_options, recovery_lock, validate_checkpoint_schedule,
)


@pytest.mark.parametrize("options", [
    {}, {"keep": 1}, {"every_steps": False}, {"every_steps": 1.5}, {"every_steps": 0},
    {"every_minutes": None, "every_steps": 1}, {"every_minutes": True}, {"every_minutes": 0},
    {"every_minutes": float("nan")}, {"every_minutes": float("inf")}, {"every_minutes": 1e308},
    {"every_minutes": 10**400}, {"every_steps": 1, "keep": False}, {"every_minutes": 1, "keep": 0},
])
def test_invalid_periodic_options_fail_before_worker_start(options):
    output = {"save_strategy": "periodic", **options}
    with pytest.raises(TrainingProfileError):
        validate_checkpoint_schedule(output)
    with pytest.raises(TrainingRuntimeError):
        periodic_recovery_options({"scientific": {"output": output}})


def test_checkpoint_strategy_and_profile_bounds():
    validate_checkpoint_schedule({"save_strategy": "final"}, allow_periodic=False)
    for key in ("every_steps", "every_minutes", "keep"):
        with pytest.raises(TrainingProfileError):
            validate_checkpoint_schedule({"save_strategy": "final", key: 1})
    periodic = {"save_strategy": "periodic", "every_steps": 10**9, "every_minutes": 10**6, "keep": 1000}
    validate_checkpoint_schedule(periodic)
    for key in ("every_steps", "every_minutes", "keep"):
        with pytest.raises(TrainingProfileError, match=key):
            validate_checkpoint_schedule({**periodic, key: periodic[key] + 1})
    with pytest.raises(TrainingProfileError):
        validate_checkpoint_schedule(periodic, allow_periodic=False)


@pytest.mark.parametrize("extra, saved_steps", [
    ({}, [None, 2, 2, 4, 4]),
    ({"every_steps": 3}, [None, 2, 3, 3, 5]),
])
def test_time_recovery_saves_at_next_boundary_and_resets_timer(tmp_path, monkeypatch, extra, saved_steps):
    from ovlab_policy_sdk import training_resume

    now = 100.0
    monkeypatch.setattr(training_resume.time, "monotonic", lambda: now)
    output = {"save_strategy": "periodic", "every_minutes": 0.25, "keep": 1, **extra}
    validate_checkpoint_schedule(output)
    options = periodic_recovery_options({"scientific": {"output": output}})
    assert options == {"every_minutes": 0.25, "keep": 1, **extra}
    (tmp_path / "metrics.jsonl").touch()
    with recovery_lock(tmp_path):
        recovery = TrainingRecovery(tmp_path, {}, **options)
        for step, now in enumerate([114., 115., 125., 130., 140.], start=1):
            recovery.checkpoint(step, lambda path: path.write_bytes(b"state"))
            assert (recovery.point.step if recovery.point else None) == saved_steps[step - 1]
        assert list(recovery.root.glob("*.state")) == [recovery.point.path]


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
