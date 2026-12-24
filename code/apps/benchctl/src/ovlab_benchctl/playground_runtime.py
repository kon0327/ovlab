"""Find this user's local Playground sessions and the services they created."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import tempfile
import time

from .model_deployment import ModelDeployment


def playground_deployment(root, **kwargs):
    owner = ModelDeployment(root, **kwargs)
    scope = hashlib.sha256(os.fsencode(root.resolve()) + b"\0" + os.fsencode(owner.data_root)).hexdigest()[:24]
    owner.managed_by = f"playground-{os.getuid()}-{scope}"
    return owner


def _directory(owner):
    directory = Path(tempfile.gettempdir()) / f"ovlab-{owner.managed_by}"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if directory.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError(f"Expected a private Playground runtime directory at {directory}")
    return directory


@contextmanager
def running(owner):
    # The open file itself identifies this process even after a crash and PID reuse.
    directory = _directory(owner)
    with tempfile.NamedTemporaryFile(dir=directory, prefix=f"{os.getpid()}-") as marker:
        marker.write(str(marker.fileno()).encode())
        marker.flush()
        yield


def _active(path, pid):
    try:
        if path.is_symlink() or not path.is_file():
            return False
        descriptor = int(path.read_text())
        return path.samefile(f"/proc/{pid}/fd/{descriptor}")
    except (ValueError, FileNotFoundError, ProcessLookupError):
        return False


def _interrupt(path, pid):
    try:
        # Keep the process handle open across the identity check and the signal.
        fd = os.open(f"/proc/{pid}", os.O_DIRECTORY | os.O_RDONLY)
        try:
            if not _active(path, pid):
                return False
            signal.pidfd_send_signal(fd, signal.SIGINT)
            return True
        finally:
            os.close(fd)
    except (FileNotFoundError, ProcessLookupError):
        return False


def stop(owner, *, timeout=60):
    errors, sessions, models = [], [], []
    # A signalled session may finish its own cleanup before the sweep below.
    # Include those same instances in the CLI summary.
    before = {}
    for path in owner.state_root.glob("*/deployment.json"):
        if path.is_symlink() or path.parent.is_symlink():
            continue
        try:
            record = json.loads(path.read_text())
            if record.get("managed_by") == owner.managed_by and record.get("status") == "ready":
                before[path] = record["container_id"]
        except (OSError, ValueError, KeyError, AttributeError):
            continue
    for path in _directory(owner).glob("[0-9]*-*"):
        try:
            pid = int(path.name.split("-", 1)[0])
            if _interrupt(path, pid):
                sessions.append((path, pid))
        except (ValueError, OSError) as exc:
            errors.append(f"{path.name}: {exc}")
    deadline = time.monotonic() + timeout
    for path, pid in sessions:
        while _active(path, pid):
            if time.monotonic() >= deadline:
                errors.append(f"Playground {pid} is still shutting down. Run playground stop again.")
                break
            time.sleep(0.1)

    # Sweep leftovers from older sessions and interrupted launches.
    for path in sorted(owner.state_root.glob("*/deployment.json")):
        if path.is_symlink() or path.parent.is_symlink():
            continue
        try:
            record = json.loads(path.read_text())
            if record.get("managed_by") != owner.managed_by:
                continue
            if record.get("status") == "stopped":
                if sessions and path in before and before[path] == record.get("container_id"):
                    models.append(path.parent.name)
            elif owner.stop_owned(path.parent.name):
                models.append(path.parent.name)
        except Exception as exc:
            errors.append(f"{path.parent.name}: {exc}")
    if errors:
        raise RuntimeError("Could not complete Playground shutdown:\n" + "\n".join(errors))
    return {"sessions": len(sessions), "models": models}
