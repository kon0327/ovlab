"""One outer worker owns the signal handler, lock and lifecycle of a DDP run."""
import json
import os
import sys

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


def _incomplete_trainer(plan, context):
    import torch.distributed as dist

    if dist.get_rank() == 0:
        if plan["mode"] != "stale":
            result = dict(status="checkpointing", run_id=context.run_id)
            (context.root / "result.json").write_text(json.dumps(result))
    elif plan["mode"] == "exit":
        raise SystemExit(0)
    elif plan["mode"] == "pause":
        raise TrainingPaused("only one rank paused")


@pytest.mark.parametrize(("mode", "error"), [
    ("exit", "rank 1.*without"),
    ("pause", "disagree"),
    ("stale", "did not publish"),
])
def test_spawn_requires_all_ranks_and_a_fresh_result(tmp_path, monkeypatch, mode, error):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("requires the PyTorch Gloo backend")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    context = TrainingRunContext("test", tmp_path, {"mode": mode})
    if mode == "stale":
        (tmp_path / "result.json").write_text(json.dumps(dict(status="checkpointing", run_id=context.run_id)))
    with pytest.raises(TrainingRuntimeError, match=error):
        spawn_training(_incomplete_trainer, context, 2, backend="gloo")


def _logging_trainer(plan, context):
    import torch.distributed as dist

    rank = dist.get_rank()
    print(f"training rank {rank}")
    print(f"warning rank {rank}", file=sys.stderr)
    os.write(2, f"native rank {rank}\n".encode())
    dist.barrier()
    # One native writer splits a UTF-8 character around another rank's output.
    if rank == 0:
        os.write(2, "ž".encode()[:1])
    dist.barrier()
    if rank == 1:
        os.write(2, b"interleaved\n")
    dist.barrier()
    if rank == 0:
        os.write(2, "žluťoučký\n".encode()[1:])
        # Larger than pipe capacity, with UTF-8 crossing read boundaries.
        print("žluťoučký" * 16000, end="", flush=True)
        if plan["fail"]:
            raise RuntimeError("after output")
        result = dict(status="checkpointing", run_id=context.run_id)
        (context.root / "result.json").write_text(json.dumps(result))


@pytest.mark.parametrize("fail", [False, True])
def test_spawn_relays_all_ranks_to_worker_console_and_run_logs(tmp_path, monkeypatch, capsys, fail):
    from ovlab_benchctl import training_worker

    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("requires the PyTorch Gloo backend")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")

    def run(root, **kwargs):
        context = TrainingRunContext("test", root, {"fail": fail})
        return spawn_training(_logging_trainer, context, 2, backend="gloo")

    monkeypatch.setattr(training_worker, "_train", run)
    if fail:
        from torch.multiprocessing.spawn import ProcessRaisedException

        with pytest.raises(ProcessRaisedException, match="after output"):
            training_worker._logged_train(tmp_path)
    else:
        training_worker._logged_train(tmp_path)
    captured = capsys.readouterr()
    stdout = (tmp_path / "logs/stdout.log").read_text()
    stderr = (tmp_path / "logs/stderr.log").read_text()
    for rank in (0, 1):
        assert stdout.count(f"training rank {rank}") == captured.out.count(f"training rank {rank}") == 1
        for kind in ("warning", "native"):
            marker = f"{kind} rank {rank}"
            assert stderr.count(marker) == captured.err.count(marker) == 1
            assert marker not in stdout
    assert "žluťoučký" * 16000 in stdout
    for marker in ("interleaved", "žluťoučký"):
        assert stderr.count(marker) == captured.err.count(marker) == 1
    assert stdout == captured.out
