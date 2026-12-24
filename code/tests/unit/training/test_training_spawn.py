"""One outer worker owns the signal handler, lock and lifecycle of a DDP run."""
import json

import pytest

from ovlab_policy_sdk.training_errors import TrainingRuntimeError
from ovlab_policy_sdk.training_resume import TrainingPaused, TrainingRecovery, recovery_lock
from ovlab_policy_sdk.training_spawn import spawn_training
from ovlab_policy_sdk.training_support import TrainingRunContext


def _trainer(plan, context):
    import torch.distributed as dist

    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    step = 2 if context.recovery.point else 1
    if rank == 0:
        with (context.root / "metrics.jsonl").open("a") as out:
            out.write(f"{step}\n")
    context.recovery.checkpoint(step, lambda path: path.write_text(f"{rank} {step}"))
    if rank == 0:
        result = dict(status="checkpointing", run_id=context.run_id, step=step)
        (context.root / "result.json").write_text(json.dumps(result))


def test_spawn_forwards_pause_and_resumes_without_serializing_the_probe(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("requires the PyTorch Gloo backend")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    metrics = tmp_path / "metrics.jsonl"
    metrics.touch()
    with recovery_lock(tmp_path):
        for stop in (True, False):
            recovery = TrainingRecovery(tmp_path, {"workers": 2}, every_steps=3,
                                        should_stop=lambda: stop and metrics.read_text() == "1\n")
            recovery.restore()
            context = TrainingRunContext("train", tmp_path, {}, recovery=recovery)
            if stop:
                with pytest.raises(TrainingPaused):
                    spawn_training(_trainer, context, 2, backend="gloo")
                assert recovery.stop_requested and recovery.point.step == 1
                assert not (tmp_path / "result.json").exists()
            else:
                result = spawn_training(_trainer, context, 2, backend="gloo")
                assert result["step"] == 2
    assert metrics.read_text() == "1\n2\n"


def test_rejects_external_world_before_starting_any_children(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(TrainingRuntimeError, match="external process group"):
        spawn_training(_trainer, TrainingRunContext("test", tmp_path, {}), 2)
