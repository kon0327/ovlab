"""Intermediate validation and durable exports at completed optimizer steps."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .training_errors import TrainingProfileError, TrainingRuntimeError
from .training_identity import atomic_json, canonical_json, inventory, sha256_file


@dataclass(frozen=True)
class TrainingMilestones:
    max_steps: int
    exports: tuple[int, ...]
    validation_every: int | None
    validation_stride: int

    @classmethod
    def from_options(cls, training, checkpointing):
        steps = training["max_steps"]
        exports = checkpointing.get("milestones", [])
        if (not isinstance(exports, list) or any(type(i) is not int or not 0 < i < steps for i in exports)
                or exports != sorted(set(exports))):
            raise TrainingProfileError("checkpointing.milestones must be increasing unique steps before max_steps")
        every = training.get("validation_every_steps")
        stride = training.get("validation_stride", 1)
        if "validation_every_steps" in training and (type(every) is not int or not 0 < every < steps):
            raise TrainingProfileError("training.validation_every_steps must be a positive step before max_steps")
        if "validation_stride" in training and (every is None or type(stride) is not int or stride < 1):
            raise TrainingProfileError("training.validation_stride requires a positive integer and validation_every_steps")
        return cls(steps, tuple(exports), every, stride)

    def validate_at(self, step: int) -> bool:
        return self.validation_every is not None and 0 < step < self.max_steps and step % self.validation_every == 0

    def verify_history(self, root: Path, through: int) -> None:
        """Check only the committed metrics prefix. A crash may leave later exports."""
        if not through or not (self.exports or self.validation_every):
            return
        with (root / "metrics.jsonl").open(encoding="utf-8") as metrics:
            for step in range(1, through + 1):
                line = metrics.readline()
                if not line:
                    raise TrainingRuntimeError(f"missing training metrics at step {step}")
                row = json.loads(line)
                if (row["optimizer_step"] != step or ("milestone" in row) != (step in self.exports)
                        or ("validation" in row) != self.validate_at(step)
                        or ("validation" in row and not isinstance(row["validation"], dict))):
                    raise TrainingRuntimeError(f"inconsistent intermediate events at step {step}")
                if step in self.exports:
                    _verify(root, step, row["milestone"])


def _manifest(path: Path, step: int):
    payload = path / "payload"
    if (path.parent.is_symlink() or path.is_symlink() or payload.is_symlink() or not payload.is_dir()
            or any(p.is_symlink() or not (p.is_dir() or p.is_file()) for p in payload.rglob("*"))):
        raise TrainingRuntimeError(f"invalid milestone payload at step {step}")
    files, digest, size = inventory(payload)
    if not files or not size:
        raise TrainingRuntimeError(f"empty milestone at step {step}")
    return {"schema_version": "ovlab.training-milestone/v1", "optimizer_step": step,
            "files": files, "payload_sha256": digest, "size_bytes": size}


def _verify(root, step, expected):
    relative = f"milestones/step-{step:07d}"
    directory = root / relative
    path = directory / "milestone.json"
    manifest = _manifest(directory, step)
    if (path.is_symlink() or not path.is_file() or path.read_bytes() != canonical_json(manifest)
            or expected != {"path": relative, "manifest_sha256": sha256_file(path)}):
        raise TrainingRuntimeError(f"milestone mismatch at step {step}")


def publish_milestone(root: Path, step: int, export) -> dict:
    """Stage a plugin's payload beside its destination and never replace a saved step."""
    if type(step) is not int or step < 1:
        raise TrainingRuntimeError("invalid milestone step")
    relative = f"milestones/step-{step:07d}"
    target = root / relative
    if target.parent.is_symlink() or target.is_symlink():
        raise TrainingRuntimeError("invalid milestone destination")
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".export-") as stage:
        directory = Path(stage) / "step"
        directory.mkdir()
        export(directory / "payload")
        document = _manifest(directory, step)
        for item in document["files"]:
            with (directory / "payload" / item["path"]).open("rb") as stream:
                os.fsync(stream.fileno())
        path = directory / "milestone.json"
        atomic_json(path, document)
        receipt = {"path": relative, "manifest_sha256": sha256_file(path)}
        if target.exists():
            # A preemption between export and the recovery boundary replays this step.
            _verify(root, step, receipt)
        else:
            directory.rename(target)
            fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    return receipt
