"""Cooperative OVLAB GPU leases for one host and shared data root."""

from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import time

from ovlab_execution_sdk import ExecutionCompatibilityError
from ovlab_execution_sdk.contracts import gpu_device_list


def slurm_allocation(environment):
    if not environment.get("SLURM_JOB_ID"):
        return ()
    try:
        return gpu_device_list(environment.get("CUDA_VISIBLE_DEVICES", ""))
    except ValueError as exc:
        raise ExecutionCompatibilityError("Slurm GPU allocation requires a valid CUDA_VISIBLE_DEVICES list") from exc


def resolve_devices(selectors, allocation):
    """Resolve logical selectors once, using the same rules for locking and launch."""
    if not allocation:
        return selectors
    selected = []
    for device in selectors:
        if device.isdecimal():
            index = int(device)
            if index >= len(allocation):
                raise ExecutionCompatibilityError("requested GPU index is outside the Slurm allocation")
            selected.append(allocation[index])
        elif device in allocation:
            selected.append(device)
        else:
            raise ExecutionCompatibilityError("requested GPU UUID is outside the Slurm allocation")
    if len(set(selected)) != len(selected):
        raise ExecutionCompatibilityError("GPU selectors resolve to the same Slurm device")
    return tuple(selected)


def _device_index(device):
    if device.isdecimal():
        return int(device)
    # UUIDs (including unique prefixes) must contend with numeric selectors.
    try:
        index = subprocess.run(
            ["nvidia-smi", f"--id={device}", "--query-gpu=index", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise ExecutionCompatibilityError(f"cannot resolve GPU UUID {device} to a unique index") from exc
    if not index.isdecimal():
        raise ExecutionCompatibilityError(f"cannot resolve GPU UUID {device} to a unique index")
    return int(index)


@contextmanager
def lease_gpus(environment, *, count=1, data_root=None, timeout=None):
    """Yield logical IDs. Release partial sets before waiting, and never unlink active lock files."""
    if type(count) is not int or count < 0:
        raise ExecutionCompatibilityError("GPU count must be a non-negative integer")
    if not count:
        yield ()
        return
    allocation = slurm_allocation(environment)
    default = ",".join(map(str, range(len(allocation)))) if allocation else "0"
    pool = environment.get("OVLAB_GPU_POOL", environment.get("OVLAB_GPU_DEVICE", default))
    try:
        selectors = gpu_device_list(pool)
    except ValueError as exc:
        raise ExecutionCompatibilityError(f"invalid OVLAB GPU pool: {exc}") from exc
    if count > len(selectors):
        raise ExecutionCompatibilityError(f"requested {count} GPUs but the GPU pool only contains {len(selectors)}")
    indices = [_device_index(device) for device in resolve_devices(selectors, allocation)]
    if len(set(indices)) != len(indices):
        raise ExecutionCompatibilityError("GPU pool selectors resolve to the same device")

    root = environment.get("OVLAB_DATA_ROOT") or data_root or environment.get("OVLAB_MODEL_DATA_ROOT")
    if not root and environment.get("OVLAB_RUNS_ROOT"):
        root = Path(environment["OVLAB_RUNS_ROOT"]).parent
    if not root:
        raise ExecutionCompatibilityError("GPU leases require an OVLAB data root")
    host = hashlib.sha256(socket.gethostname().encode()).hexdigest()[:16]
    directory = Path(root).expanduser().resolve() / ".gpu-leases" / host
    directory.mkdir(parents=True, exist_ok=True)
    deadline = None if timeout is None else time.monotonic() + timeout
    waiting = False
    while True:
        with ExitStack() as locks:
            selected = {}
            for selector, index in zip(selectors, indices):
                path = directory / f"gpu-{index}.lock"
                fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o660)
                locks.callback(os.close, fd)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                selected[selector] = index
                if len(selected) == count:
                    if waiting:
                        from .workflow_events import gpu_event
                        gpu_event(environment, "gpu_acquired")
                    if "OVLAB_REQUIRE_FREE_GIB" in environment:
                        from .workflow_targets import check_vram
                        for physical in selected.values():
                            check_vram(str(physical), float(environment["OVLAB_REQUIRE_FREE_GIB"]))
                    yield tuple(selected)
                    return
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for {count} GPUs from pool {pool}")
        if not waiting:
            from .workflow_events import gpu_event
            gpu_event(environment, "waiting_for_gpu")
            waiting = True
        time.sleep(0.1)
