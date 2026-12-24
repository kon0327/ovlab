"""Real Gloo workers exercise rank-local restore and atomic publication."""
from datetime import timedelta
import os
import random
import tarfile

import pytest

from ovlab_policy_sdk.training_data import TrainingBatchPlan
from ovlab_policy_sdk.training_distributed import DistributedRecovery
from ovlab_policy_sdk.training_errors import TrainingRuntimeError
from ovlab_policy_sdk.training_resume import TrainingPaused, TrainingRecovery, recovery_lock
from ovlab_policy_sdk.training_torch import TorchIndexedRecovery


def _manager(root, rank, *, every=3):
    if rank:
        return None
    (root / "metrics.jsonl").touch()
    manager = TrainingRecovery(root, {"id": root.name}, every_steps=every, keep=1)
    manager.restore()
    return manager


def _train(root, rank, *, pause=False):
    import numpy as np
    import torch

    manager = _manager(root, rank)
    group = DistributedRecovery(manager)
    resumed = group.point is not None
    seed = (100 if resumed else 10) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.35))
    ddp = torch.nn.parallel.DistributedDataParallel(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    session = TorchIndexedRecovery(
        group, plan=TrainingBatchPlan("a" * 64, 15, 4, 7, drop_last=True),
        load_batch=lambda ids: torch.tensor([[index, 1.] for index in ids[rank::2]]),
        parameters=dict(model.named_parameters()), buffers={}, optimizer=optimizer,
        accumulation=2, max_steps=4,
    )
    if resumed:
        assert session.step == 2 and session.evidence == {"rank": rank}
        assert session.batches_consumed == 4
    for step in range(session.step + 1, 5):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(2):
            x = session.next_batch() + random.gauss(0, 1) + float(np.random.randn())
            ddp(x).square().mean().backward()
        optimizer.step()
        if rank == 0:
            with manager.metrics.open("a") as stream:
                stream.write(f"{step} {session.batch_indices}\n")
        if pause and step == 2 and rank == 0:
            manager.request_stop()
        session.checkpoint(step, evidence={"rank": rank})
    assert group.point.step == 3
    return (model.state_dict(), optimizer.state_dict(), session.cursor, random.random(),
            float(np.random.randn()), torch.rand(3))


def _test_group(rank, root):
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(root / "init").as_uri(),
                            timeout=timedelta(seconds=30))
    try:
        baseline, interrupted = root / "baseline", root / "interrupted"
        expected = _train(baseline, rank)
        with pytest.raises(TrainingPaused, match="step 2"):
            _train(interrupted, rank, pause=True)
        if rank == 0:
            with (interrupted / "metrics.jsonl").open("a") as stream:
                stream.write("uncommitted")
        actual = _train(interrupted, rank)
        torch.testing.assert_close(actual[:2], expected[:2], atol=0, rtol=0)
        assert actual[2:5] == expected[2:5]
        assert torch.equal(actual[5], expected[5])
        assert (baseline / "metrics.jsonl").read_bytes() == (interrupted / "metrics.jsonl").read_bytes()
        assert [p.name for p in (interrupted / "recovery").glob("step-*.state")] == ["step-3.state"]

        group = DistributedRecovery(_manager(interrupted, rank))
        with pytest.raises(TrainingRuntimeError, match="different training identities"):
            group.initialize(str(rank), lambda *_: pytest.fail("should not restore"))
        def read(stream, step):
            if rank == 1:
                raise ValueError("invalid rank state")

        with pytest.raises(TrainingRuntimeError, match="rank 1: ValueError"):
            group.initialize("equal", read)

        bad = _manager(root, rank, every=1)
        group = DistributedRecovery(bad)

        def write(path):
            path.write_bytes(bytes([rank]))

        with pytest.raises(TrainingRuntimeError, match="different optimizer steps"):
            group.checkpoint(rank + 1, write)
        group.checkpoint(1, write)
        manifest = root / "recovery" / "latest.json"
        committed = manifest.read_bytes()

        def partial(path):
            write(path)
            if rank == 1:
                raise OSError("disk full")

        with pytest.raises(TrainingRuntimeError, match="rank 1.*disk full"):
            group.checkpoint(2, partial)
        assert manifest.read_bytes() == committed
        assert group.point.step == 1
        with pytest.raises(TrainingRuntimeError, match="rank 1.*state file"):
            group.checkpoint(2, lambda path: write(path) if rank == 0 else None)
        assert manifest.read_bytes() == committed
        with pytest.MonkeyPatch.context() as patch:
            if rank == 0:
                patch.setattr(bad, "_should_stop", lambda: 1 / 0)
            with pytest.raises(TrainingRuntimeError, match="ZeroDivisionError"):
                group.checkpoint(2, write)
        with pytest.MonkeyPatch.context() as patch:
            def lost_manifest(*args, **kwargs):
                raise OSError("manifest publication failed")

            if rank == 0:
                patch.setattr("ovlab_policy_sdk.training_resume.atomic_json", lost_manifest)
            with pytest.raises(TrainingRuntimeError, match="rank 0.*publication failed"):
                group.checkpoint(2, write)
            assert manifest.read_bytes() == committed
            assert group.point.step == 1
        dist.barrier()
        if rank == 1:
            group.request_stop()
        with pytest.raises(TrainingPaused, match="step 2"):
            group.checkpoint(2, write)
        assert group.point.step == 2
        if rank == 0:
            assert bad.stop_requested
            assert not list(bad.root.glob("pending-*"))
            # Inventory must be checked before invoking a rank's state reader.
            with tarfile.open(bad.point.path, "w"):
                pass
        dist.barrier()
        with pytest.raises(TrainingRuntimeError, match="rank inventory"):
            group.initialize("equal", read)
    finally:
        dist.destroy_process_group()


def _crash_worker(rank, root):
    import torch.distributed as dist

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(root / "init").as_uri(),
                            timeout=timedelta(seconds=30))
    group = DistributedRecovery(_manager(root, rank, every=1))

    def write(path):
        path.write_bytes(bytes([rank]))

    if rank == 0:
        (root / "metrics.jsonl").write_bytes(b"one\n")
    group.checkpoint(1, write)
    if rank == 0:
        with (root / "metrics.jsonl").open("ab") as stream:
            stream.write(b"two\n")

    def fail(path):
        write(path)
        if rank == 1:
            (root / "worker-exited-after-write").touch()
            os._exit(23)

    group.checkpoint(2, fail)


def _torch_cpu(monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("requires the PyTorch Gloo backend")
    return torch


def test_ddp_exact_restore_and_collective_failures(tmp_path, monkeypatch):
    torch = _torch_cpu(monkeypatch)
    for folder in ("baseline", "interrupted"):
        (tmp_path / folder / "recovery").mkdir(parents=True)
    with recovery_lock(tmp_path):
        torch.multiprocessing.spawn(_test_group, args=(tmp_path,), nprocs=2)


def test_lost_rank_leaves_previous_group_and_metrics_recoverable(tmp_path, monkeypatch):
    torch = _torch_cpu(monkeypatch)
    from torch.multiprocessing.spawn import ProcessException

    with recovery_lock(tmp_path):
        with pytest.raises(ProcessException):
            torch.multiprocessing.spawn(_crash_worker, args=(tmp_path,), nprocs=2)
        assert (tmp_path / "worker-exited-after-write").is_file()
        manager = _manager(tmp_path, rank=0)
        assert manager.point.step == 1
        assert manager.metrics.read_bytes() == b"one\n"
        assert not (manager.root / "step-2.state").exists()
