"""One host worker supervises local DDP ranks and owns the pause signal."""

from __future__ import annotations

import codecs
from contextlib import contextmanager, ExitStack
import json
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory

from .training_errors import TrainingRuntimeError
from .training_resume import TrainingPaused, TrainingRecovery
from .training_support import TrainingRunContext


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
def _worker_output(spawn):
    # The parent owns any console tee, log files and redirect_stdout contexts.
    # Native warnings also go through these two POSIX pipes, independently
    # of the pause channel. No parent stream is pickled or reopened by ranks.
    with ExitStack() as stack:
        outputs, writers = {}, []
        for stream in (sys.stdout, sys.stderr):
            source, sink = spawn.Pipe(duplex=False)
            outputs[stack.enter_context(source)] = stream, codecs.getincrementaldecoder("utf-8")(errors="replace")
            writers.append(stack.enter_context(sink))
        try:
            yield writers, outputs
        finally:
            # join() may observe completion before the last buffered writes.
            while outputs and (ready := wait(list(outputs), timeout=0)):
                for source in ready:
                    _relay(outputs, source)


def _worker(rank, size, backend, trainer, context, rendezvous, options, channel, writers):
    # Reconfigure before replacing a potentially seekable Slurm log with a pipe.
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    for fd, sink in enumerate(writers, start=1):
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
            if rank == 0:
                channel.send("paused")
                # Do not let the parent finish join() before seeing the pause.
                channel.recv()
    finally:
        dist.destroy_process_group()
        channel.close()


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
    spawn = mp.get_context("spawn")
    parent_channel, child_channel = spawn.Pipe()
    paused = False
    with (TemporaryDirectory(prefix="ovlab-ddp-") as directory, parent_channel, child_channel,
          _worker_output(spawn) as (writers, outputs)):
        rendezvous = (Path(directory) / "store").as_uri()
        workers = mp.spawn(_worker, args=(world_size, backend, trainer, child, rendezvous, options, child_channel, writers),
                           nprocs=world_size, join=False)
        child_channel.close()
        for sink in writers:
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
                    if message == "poll":
                        parent_channel.send(recovery.poll_stop())
                    elif message == "paused":
                        paused = True
                        parent_channel.send(True)
                    else:
                        raise TrainingRuntimeError("unexpected child training status")
        except BaseException:
            for process in workers.processes:
                if process.is_alive():
                    process.terminate()
            for process in workers.processes:
                process.join()
            raise
    if paused:
        previous = recovery.point.step if recovery is not None and recovery.point is not None else 0
        if recovery is None or recovery.restore() is None or recovery.point.step <= previous:
            raise TrainingRuntimeError("distributed pause did not commit a recovery point")
        recovery.request_stop()
        raise TrainingPaused(f"saved distributed training at step {recovery.point.step}")
    result = json.loads((context.root / "result.json").read_text(encoding="utf-8"))
    if result.get("status") != "checkpointing" or result.get("run_id") != context.run_id:
        raise TrainingRuntimeError("distributed trainer did not publish its checkpointing result")
    return result
