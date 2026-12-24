"""Portable recovery checkpoints for trainers that opt in to segmented execution."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import time
from typing import Callable, Mapping

from .training_errors import TrainingProfileError, TrainingRuntimeError
from .training_identity import SHA256_RE, atomic_json, canonical_json, sha256_file


PAUSED_EXIT_CODE = 75
PERIODIC_OPTIONS = ("every_steps", "every_minutes", "keep")
_SCHEMA = "ovlab.training-recovery/v1"
_STATE_NAME = re.compile(r"step-([0-9]+)\.state")


class TrainingPaused(TrainingRuntimeError):
    """The trainer has committed its state at a safe stopping point."""


@dataclass(frozen=True, slots=True)
class RecoveryPoint:
    step: int
    path: Path
    metrics_bytes: int


def _validate_periodic(options: Mapping[str, object]) -> None:
    if "every_steps" not in options and "every_minutes" not in options:
        raise TrainingRuntimeError("periodic recovery requires every_steps or every_minutes")
    if "every_steps" in options:
        steps = options["every_steps"]
        if type(steps) is not int or steps < 1:
            raise TrainingRuntimeError("checkpointing.every_steps must be a positive integer")
    if "every_minutes" in options:
        minutes = options["every_minutes"]
        if type(minutes) not in (int, float) or not 0 < minutes < sys.float_info.max / 60:
            raise TrainingRuntimeError("checkpointing.every_minutes must give a finite positive interval in seconds")
    keep = options.get("keep", 2)
    if type(keep) is not int or keep < 1:
        raise TrainingRuntimeError("checkpointing.keep must be a positive integer")


def validate_checkpoint_schedule(output: Mapping[str, object], *, allow_periodic: bool = True,
                                 max_interval_steps: int = 10**9) -> None:
    """Validate a final or periodic profile without inserting defaults into its identity."""
    strategy = output.get("save_strategy")
    if strategy == "final":
        if any(key in output for key in PERIODIC_OPTIONS):
            raise TrainingProfileError("checkpointing intervals and keep require save_strategy: periodic")
        return
    if strategy != "periodic" or not allow_periodic:
        raise TrainingProfileError("unsupported checkpointing.save_strategy for this trainer")
    try:
        _validate_periodic(output)
    except TrainingRuntimeError as exc:
        raise TrainingProfileError(str(exc)) from exc
    for key, limit in (("every_steps", max_interval_steps), ("every_minutes", 10**6), ("keep", 1000)):
        if key in output and output[key] > limit:
            raise TrainingProfileError(f"checkpointing.{key} must not exceed {limit}")


def periodic_recovery_options(plan: Mapping[str, object]) -> dict[str, object] | None:
    output = plan.get("scientific", {}).get("output", {})
    if output.get("save_strategy") != "periodic":
        return None
    _validate_periodic(output)
    return {key: output[key] for key in PERIODIC_OPTIONS if key in output}


@contextmanager
def recovery_lock(run_root: Path, *, deployment: bool = False):
    """Serialize host deployments independently of the worker/finalizer lock."""
    import fcntl

    root = run_root / "recovery"
    if root.is_symlink():
        raise TrainingRuntimeError("recovery directory is a symbolic link")
    root.mkdir(mode=0o770, exist_ok=True)
    if root.stat().st_uid == os.getuid():
        root.chmod(0o2770)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    name = "deployment.lock" if deployment else "segment.lock"
    with os.fdopen(os.open(root / name, flags, 0o660), "r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
                raise TrainingRuntimeError("another recovery process owns this run") from exc
        yield


class TrainingRecovery:
    """Owns durability and scheduling. The trainer owns the state file format."""

    def __init__(self, root: Path, contract: Mapping[str, object], *,
                 every_steps: int | None = None, every_minutes: float | None = None, keep: int = 2,
                 should_stop: Callable[[], bool] | None = None):
        self._should_stop = should_stop
        options: dict[str, object] = {"keep": keep}
        if every_steps is not None:
            options["every_steps"] = every_steps
        if every_minutes is not None:
            options["every_minutes"] = every_minutes
        _validate_periodic(options)
        self.root = root / "recovery"
        self.metrics = root / "metrics.jsonl"
        self.contract = json.loads(canonical_json(contract))
        self.every_steps = every_steps
        self.every_seconds = 60 * every_minutes if every_minutes is not None else None
        self.keep = keep
        self.point: RecoveryPoint | None = None
        self.stop_requested = False
        self._last_save = time.monotonic()
        self._metrics_bytes = 0
        self._metrics_digest = sha256()

    def restore(self) -> RecoveryPoint | None:
        """Verify the latest committed file and trim uncommitted metrics."""
        latest = self.root / "latest.json"
        if latest.is_symlink():
            raise TrainingRuntimeError("recovery manifest is a symbolic link")
        if not latest.exists():
            self._restore_metrics(0)
            return None
        try:
            document = json.loads(latest.read_text(encoding="utf-8"))
            if not isinstance(document, dict) or document.get("schema_version") != _SCHEMA:
                raise ValueError("unsupported recovery manifest schema")
            recorded = document["contract"]
            if recorded != self.contract:
                names = sorted(set(recorded) | set(self.contract)) if isinstance(recorded, dict) else []
                differences = [name for name in names if name not in recorded or name not in self.contract
                               or recorded[name] != self.contract[name]]
                raise ValueError("recovery contract changed" + (f" ({', '.join(differences)})" if differences else ""))
            step, metrics_bytes = document["step"], document["metrics_bytes"]
            if type(step) is not int or step < 1 or type(metrics_bytes) is not int or metrics_bytes < 0:
                raise ValueError("invalid recovery step or metrics offset")
            path = self.root / f"step-{step}.state"
            if path.is_symlink() or not path.is_file() or sha256_file(path) != document["sha256"]:
                raise ValueError("recovery state SHA-256 mismatch")
            metrics_digest = document["metrics_sha256"]
            if not isinstance(metrics_digest, str) or not SHA256_RE.fullmatch(metrics_digest):
                raise ValueError("invalid committed metrics SHA-256")
        except (OSError, KeyError, ValueError) as exc:
            raise TrainingRuntimeError(f"cannot restore training: {exc}") from exc
        self._restore_metrics(metrics_bytes, metrics_digest)
        self.point = RecoveryPoint(step, path, metrics_bytes)
        self._last_save = time.monotonic()
        return self.point

    def request_stop(self) -> None:
        self.stop_requested = True

    def poll_stop(self) -> bool:
        """Check both signal requests and the worker's external pause probe."""
        if self._should_stop is not None and self._should_stop():
            self.request_stop()
        return self.stop_requested

    def checkpoint_due(self, step: int) -> bool:
        """Decide the save cadence once, on the process owning the run."""
        if type(step) is not int or step < 1 or (self.point is not None and step <= self.point.step):
            raise TrainingRuntimeError("recovery steps must advance beyond the last saved step")
        steps_due = self.every_steps is not None and step % self.every_steps == 0
        time_due = self.every_seconds is not None and time.monotonic() - self._last_save >= self.every_seconds
        return self.poll_stop() or steps_due or time_due

    def checkpoint(self, step: int, write_state: Callable[[Path], None]) -> None:
        """Check after a completed optimizer step and its durable metrics write.

        The callback writes a single opaque file at the supplied path. A stop
        request is reported only after state and its manifest are durable.
        """
        if self.checkpoint_due(step):
            self._save(step, write_state)
            if self.stop_requested:
                raise TrainingPaused(f"saved recovery state at step {step}")

    def _restore_metrics(self, count: int, expected_sha256: str | None = None) -> None:
        if self.metrics.is_symlink():
            raise TrainingRuntimeError("training metrics are a symbolic link")
        digest = sha256()
        with self.metrics.open("r+b") as metrics:
            size = os.fstat(metrics.fileno()).st_size
            self._hash_metrics(metrics, count, digest)
            if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
                raise TrainingRuntimeError("committed training metrics SHA-256 mismatch")
            if size != count:
                metrics.truncate(count)
                metrics.flush()
                os.fsync(metrics.fileno())
        self._metrics_bytes = count
        self._metrics_digest = digest

    @staticmethod
    def _hash_metrics(stream, byte_count, digest) -> None:
        if byte_count < 0:
            raise TrainingRuntimeError("training metrics are shorter than the recovery checkpoint")
        while byte_count:
            block = stream.read(min(byte_count, 1024 * 1024))
            if not block:
                raise TrainingRuntimeError("training metrics are shorter than the recovery checkpoint")
            digest.update(block)
            byte_count -= len(block)

    def _save(self, step: int, write_state: Callable[[Path], None]) -> None:
        path = self.root / f"step-{step}.state"
        # PyTorch's archive writer rejects paths whose basename starts with a dot.
        with NamedTemporaryFile(prefix="pending-", suffix=".state", dir=self.root, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            write_state(temporary)
            if temporary.is_symlink() or not temporary.is_file() or temporary.stat().st_size == 0:
                raise TrainingRuntimeError("trainer did not write a recovery state file")
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            metrics_digest = self._metrics_digest.copy()
            if self.metrics.is_symlink():
                raise TrainingRuntimeError("training metrics are a symbolic link")
            with self.metrics.open("rb") as stream:
                metrics_bytes = os.fstat(stream.fileno()).st_size
                stream.seek(self._metrics_bytes)
                self._hash_metrics(stream, metrics_bytes - self._metrics_bytes, metrics_digest)
                os.fsync(stream.fileno())
            digest = sha256_file(temporary)
            temporary.chmod(0o660)
            os.replace(temporary, path)
            atomic_json(self.root / "latest.json", {
                "schema_version": _SCHEMA, "step": step, "metrics_bytes": metrics_bytes,
                "sha256": digest, "metrics_sha256": metrics_digest.hexdigest(), "contract": self.contract,
            }, exclusive=False, mode=0o660)
        finally:
            temporary.unlink(missing_ok=True)
        self.point = RecoveryPoint(step, path, metrics_bytes)
        self._metrics_bytes = metrics_bytes
        self._metrics_digest = metrics_digest
        self._last_save = time.monotonic()
        saved = [(int(match[1]), file) for file in self.root.iterdir() if (match := _STATE_NAME.fullmatch(file.name))]
        older = sorted((entry for entry in saved if entry[0] < step), reverse=True)
        for _, file in older[self.keep - 1:]:
            file.unlink()
