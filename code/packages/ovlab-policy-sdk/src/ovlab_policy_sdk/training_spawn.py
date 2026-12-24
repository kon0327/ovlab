"""One host worker supervises local DDP ranks and owns the pause signal."""

from __future__ import annotations

import codecs
from contextlib import contextmanager, ExitStack
import json
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import stat
import sys
from tempfile import TemporaryDirectory

from .training_errors import TrainingRuntimeError
from .training_resume import TrainingPaused, TrainingRecovery
from .training_support import TrainingRunContext


_COMPLETED = 1
_PAUSED = 2


def _result_version(path: Path):
    """A previous segment may have published a result before a peer failed."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise TrainingRuntimeError("distributed trainer result must be a regular file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _relay(outputs, source):
    stream, decoder = outputs[source]
    data = os.read(source.fileno(), 65536)
    if not data:
        del outputs[source]
    text = decoder.decode(data, final=not data)
    if text:
        stream.write(text)
        stream.flush()


@contextmanager
def _worker_output(spawn, world_size):
    # The parent owns any console tee, log files and redirect_stdout contexts.
    # Give each rank its own pipes so concurrent native writes cannot inject
    # bytes in the middle of another rank's UTF-8 character.
    with ExitStack() as stack:
        outputs, writers = {}, {}
        decoder = codecs.getincrementaldecoder("utf-8")
        for rank in range(world_size):
            for fd, stream in enumerate((sys.stdout, sys.stderr), start=1):
                source, sink = spawn.Pipe(duplex=False)
                outputs[stack.enter_context(source)] = stream, decoder(errors="replace")
                writers[rank, fd] = stack.enter_context(sink)
        try:
            yield writers, outputs
        finally:
            # join() may observe completion before the last buffered writes.
            while outputs and (ready := wait(list(outputs), timeout=0)):
                for source in ready:
                    _relay(outputs, source)


def _worker(rank, size, backend, trainer, context, rendezvous, options, channel, writers, outcomes):
    # Reconfigure before replacing a potentially seekable Slurm log with a pipe.
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    for (owner, fd), sink in writers.items():
        if owner == rank:
            os.dup2(sink.fileno(), fd)
        sink.close()

    import torch
    import torch.distributed as dist
    from .training_distributed import DistributedRecovery

    def stop():
        # The host owns the signal handlers and the (possibly unpicklable)
        # pause probe. Ask it only after rank zero has persisted the metric.
        channel.send("poll")
        return channel.recv()

    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(size), LOCAL_WORLD_SIZE=str(size))
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=size)
    try:
        if options is not None:
            manager = None
            if rank == 0:
                manager = TrainingRecovery(context.root, should_stop=stop, **options)
                manager.restore()
            context.recovery = DistributedRecovery(manager)
        try:
            trainer(context.plan, context)
        except TrainingPaused:
            outcome = _PAUSED
        else:
            outcome = _COMPLETED
    finally:
        dist.destroy_process_group()
        channel.close()
    outcomes[rank] = outcome


def spawn_training(trainer, context: TrainingRunContext, world_size: int, *, backend="nccl"):
    """Run a top-level trainer function once per local device.

    Use inside the worker's existing exclusive recovery lock. Each rank
    participates in checkpoint calls. Only rank zero writes metrics, exports
    weights and produces result.json. The worker supervises child failures
    and retains the caller's signal handlers throughout.
    """
    import torch
    import torch.multiprocessing as mp

    if type(world_size) is not int or world_size < 2:
        raise TrainingRuntimeError("DDP requires at least two local ranks")
    if os.environ.get("WORLD_SIZE", "1") != "1" or torch.distributed.is_initialized():
        raise TrainingRuntimeError("start one training worker per node, without an external process group")
    if backend == "nccl" and (not torch.distributed.is_nccl_available()
                              or torch.cuda.device_count() < world_size):
        raise TrainingRuntimeError(f"DDP requires NCCL and {world_size} visible GPUs")
    if context.quantizer is not None:
        raise TrainingRuntimeError("distributed training requires the trainer to initialize its own quantizer")
    recovery = context.recovery
    options = None
    if recovery is not None:
        options = dict(contract=recovery.contract, every_steps=recovery.every_steps, keep=recovery.keep,
                       every_minutes=None if recovery.every_seconds is None else recovery.every_seconds / 60)
    # No parent CUDA object, digest, lock descriptor or pause callback crosses spawn.
    child = TrainingRunContext(context.run_id, context.root, context.plan)
    result_path = context.root / "result.json"
    previous_result = _result_version(result_path)
    spawn = mp.get_context("spawn")
    # A worker may exit with code zero without returning from the trainer.
    # Each rank owns one byte, read by the host only after joining all ranks.
    outcomes = spawn.RawArray("b", world_size)
    parent_channel, child_channel = spawn.Pipe()
    with (TemporaryDirectory(prefix="ovlab-ddp-") as directory, parent_channel, child_channel,
          _worker_output(spawn, world_size) as (writers, outputs)):
        rendezvous = (Path(directory) / "store").as_uri()
        args = world_size, backend, trainer, child, rendezvous, options, child_channel, writers, outcomes
        workers = mp.spawn(_worker, args=args, nprocs=world_size, join=False)
        child_channel.close()
        for sink in writers.values():
            sink.close()
        control = [parent_channel]
        try:
            while not workers.join(timeout=0):
                for source in wait(control + list(outputs), timeout=0.1):
                    if source is not parent_channel:
                        _relay(outputs, source)
                        continue
                    try:
                        message = parent_channel.recv()
                    except EOFError:
                        control.clear()
                        continue
                    if message != "poll" or recovery is None:
                        raise TrainingRuntimeError("unexpected child training status")
                    parent_channel.send(recovery.poll_stop())
        except BaseException:
            for process in workers.processes:
                if process.is_alive():
                    process.terminate()
            for process in workers.processes:
                process.join()
            raise
    for rank, outcome in enumerate(outcomes):
        if not outcome:
            raise TrainingRuntimeError(f"distributed rank {rank} exited without completing training")
    if len(set(outcomes)) != 1:
        raise TrainingRuntimeError("distributed ranks disagree about pausing training")
    if outcomes[0] == _PAUSED:
        previous = recovery.point.step if recovery is not None and recovery.point is not None else 0
        if recovery is None or recovery.restore() is None or recovery.point.step <= previous:
            raise TrainingRuntimeError("distributed pause did not commit a recovery point")
        recovery.request_stop()
        raise TrainingPaused(f"saved distributed training at step {recovery.point.step}")
    current_result = _result_version(result_path)
    if current_result is None or current_result == previous_result:
        raise TrainingRuntimeError("distributed trainer did not publish a new result")
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrainingRuntimeError(f"cannot read distributed trainer result: {exc}") from exc
    if not isinstance(result, dict) or result.get("status") != "checkpointing" or result.get("run_id") != context.run_id:
        raise TrainingRuntimeError("distributed trainer did not publish its checkpointing result")
    return result
