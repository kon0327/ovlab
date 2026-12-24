"""Atomic recovery for indexed trainers sharing a torch.distributed process group.

The host owns the segment lock. Rank zero owns scheduling, metrics and the
manifest. Staged rank files have no recovery authority, even after a crash.
"""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from typing import BinaryIO, Callable

from .training_errors import TrainingRuntimeError
from .training_resume import TrainingPaused, TrainingRecovery


def _member(step: int, rank: int) -> str:
    return f"ovlab-distributed-v1/step-{step}/rank-{rank}.state"


def _pack(target: Path, directory: Path, step: int, sizes: list[int]) -> None:
    # Uncompressed, seekable members let torch.load read one rank directly.
    with tarfile.open(target, "w", copybufsize=1024 * 1024) as archive:
        for rank, size in enumerate(sizes):
            path = directory / f"rank-{rank}.state"
            if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
                raise TrainingRuntimeError(f"rank {rank} recovery state changed during publication")
            info = tarfile.TarInfo(_member(step, rank))
            info.size = size
            with path.open("rb") as stream:
                archive.addfile(info, stream)


class DistributedRecovery:
    """Collectively checkpoint one opaque state file per rank in a single commit.

    Construct on every rank after initializing the default process group and
    selecting the local CUDA device for NCCL. Supply the restored manager on
    rank zero. Other ranks may pass None. Each rank needs the same run mount.
    Configure a finite process group timeout so worker loss aborts the segment.
    """

    def __init__(self, manager: TrainingRecovery | None):
        import torch
        import torch.distributed as dist

        if not dist.is_initialized() or dist.get_world_size() < 2:
            raise TrainingRuntimeError("distributed recovery requires an initialized multi-rank group")
        self._dist = dist
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        self._manager = manager if self.rank == 0 else None
        self.device = (torch.device("cuda", torch.cuda.current_device())
                       if dist.get_backend() == "nccl" else torch.device("cpu"))
        self.stop_requested = False

        def initial_point():
            if manager is None:
                raise TrainingRuntimeError("rank zero requires a recovery manager")
            return manager.point

        self.point = self._leader(initial_point)

    @staticmethod
    def _attempt(action):
        try:
            return action(), None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    def _leader(self, action):
        """Share success or failure so no peer waits for the next collective."""
        result = [self._attempt(action) if self.rank == 0 else None]
        self._dist.broadcast_object_list(result, src=0)
        data, error = result[0]
        if error is not None:
            raise TrainingRuntimeError(f"distributed recovery rank 0: {error}")
        return data

    def _collect(self, action):
        results = [None] * self.world_size
        self._dist.all_gather_object(results, self._attempt(action))
        for rank, (_, error) in enumerate(results):
            if error is not None:
                raise TrainingRuntimeError(f"distributed recovery rank {rank}: {error}")
        return [data for data, _ in results]

    def initialize(self, identity: str, read_state: Callable[[BinaryIO, int], None]) -> None:
        """Check the shared batch plan, then restore each rank's own state."""
        if len(set(self._collect(lambda: identity))) != 1:
            raise TrainingRuntimeError("distributed recovery ranks have different training identities")
        if self.point is None:
            return

        def restore_rank():
            step = self.point.step
            with tarfile.open(self.point.path, "r:") as archive:
                members = archive.getmembers()
                if len(members) != self.world_size or any(
                    not item.isfile() or item.size <= 0 or item.name != _member(step, rank)
                    for rank, item in enumerate(members)
                ):
                    raise TrainingRuntimeError("distributed recovery rank inventory or step changed")
                with archive.extractfile(members[self.rank]) as stream:
                    read_state(stream, step)

        self._collect(restore_rank)

    def request_stop(self) -> None:
        self.stop_requested = True

    def _decision(self, step: int) -> bool:
        import torch

        def due():
            if type(step) is not int or not 1 <= step < 2**63:
                raise TrainingRuntimeError("invalid distributed optimizer step")
            return self.rank == 0 and self._manager.checkpoint_due(step)

        save, error = self._attempt(due)
        value = step if error is None else 0
        stop = self.stop_requested or (self.rank == 0 and self._manager.stop_requested)
        # One small collective per optimizer step, no object serialization
        # on the normal non-checkpoint path. Check both max and min step.
        decision = torch.tensor([value, -value, bool(save), stop, error is not None],
                                dtype=torch.int64, device=self.device)
        self._dist.all_reduce(decision, op=self._dist.ReduceOp.MAX)
        high, low, save, stop, failed = decision.tolist()
        if failed:
            errors = self._collect(lambda: error)
            raise TrainingRuntimeError(next(message for message in errors if message))
        if high != -low:
            raise TrainingRuntimeError("distributed recovery ranks reached different optimizer steps")
        if stop:
            self.request_stop()
            if self.rank == 0:
                self._manager.request_stop()
        return bool(save or stop)

    def checkpoint(self, step: int, write_state: Callable[[Path], None]) -> None:
        """Collect every rank's completed step before publishing latest.json."""
        if not self._decision(step):
            return
        with ExitStack() as stack:
            def stage():
                return stack.enter_context(TemporaryDirectory(prefix="pending-ranks-", dir=self._manager.root))

            directory = Path(self._leader(stage))

            def write_rank():
                path = directory / f"rank-{self.rank}.state"
                write_state(path)
                if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                    raise TrainingRuntimeError("trainer did not write a recovery state file")
                return path.stat().st_size

            sizes = self._collect(write_rank)

            def publish():
                self._manager._save(step, lambda path: _pack(path, directory, step, sizes))
                return self._manager.point, self._manager.stop_requested

            self.point, self.stop_requested = self._leader(publish)
        if self.stop_requested:
            raise TrainingPaused(f"saved recovery state at step {step}")
