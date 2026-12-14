"""Periodic validation and selection of the earliest minimum-loss weights."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping

from .training_errors import TrainingRuntimeError
from .training_identity import SHA256_RE, canonical_json


def _loss(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise TrainingRuntimeError("validation requires a finite loss")
    return value


def _fingerprint(saved, parameters):
    """Hash the CPU snapshot once per improvement, independently of torch.save."""
    import torch

    if not isinstance(saved, dict) or saved.keys() != parameters.keys():
        raise TrainingRuntimeError("best validation weight inventory changed")
    digest = hashlib.sha256()
    for name in sorted(parameters):
        value, expected = saved[name], parameters[name]
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.layout != torch.strided
                or value.shape != expected.shape or value.dtype != expected.dtype or not torch.isfinite(value).all()):
            raise TrainingRuntimeError(f"invalid best validation weight {name!r}")
        digest.update(canonical_json([name, str(value.dtype), list(value.shape)]))
        digest.update(memoryview(value.contiguous().reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


class BestValidationWeights:
    """Track named Torch weights using a plugin's loss and validation inputs.

    Start with step zero or restore from the committed optimizer metrics after
    TrainingRecovery.restore(). The plugin owns the evidence field names and
    stores best, initial and last together with the live optimizer state.
    """

    def __init__(self, parameters: Mapping[str, Any], *, metric: str, every_steps: int, max_steps: int):
        if not parameters or any(not isinstance(key, str) or not key for key in parameters):
            raise ValueError("validation requires named parameters")
        if not isinstance(metric, str) or not metric:
            raise ValueError("validation requires a metric name")
        if any(type(n) is not int or n < 1 for n in (every_steps, max_steps)):
            raise ValueError("validation intervals and max_steps must be positive integers")
        self.parameters = dict(parameters)
        self.metric = metric
        self.every_steps = every_steps
        self.max_steps = max_steps

    def _select(self, step, loss):
        saved = {name: tensor.detach().to(device="cpu", copy=True) for name, tensor in self.parameters.items()}
        self._digest = _fingerprint(saved, self.parameters)
        self.best = {"step": step, "loss": loss, "masters": saved}

    def start(self, initial: float) -> None:
        self.initial = self.last = _loss(initial)
        self._select(0, self.initial)
        self.step = 0

    def _due(self, step):
        return step % self.every_steps == 0 or step == self.max_steps

    def observe(self, step: int, row: dict, validate: Callable[[], float]) -> None:
        """Call after each optimizer step, before recording metrics and recovery."""
        if (type(step) is not int or step != self.step + 1 or step > self.max_steps
                or row.get("optimizer_step") != step):
            raise TrainingRuntimeError("validation requires consecutive optimizer steps")
        if step == 1:
            row["initial_" + self.metric] = self.initial
        if self._due(step):
            self.last = row[self.metric] = _loss(validate())
            if self.last < self.best["loss"]:
                self._select(step, self.last)
        row["best_validation_step"] = self.best["step"]
        row["best_" + self.metric] = self.best["loss"]
        row["best_validation_weights_sha256"] = self._digest
        self.step = step

    def restore(self, metrics: Path, step: int, *, best: dict, initial: float, last: float) -> None:
        """Recompute selection without rerunning validation or advancing any RNG."""
        if (type(step) is not int or not 1 <= step <= self.max_steps or not isinstance(best, dict)
                or type(best.get("step")) is not int):
            raise TrainingRuntimeError("invalid best validation recovery evidence")
        winning_step = count = 0
        winning_loss = latest = _loss(initial)
        digest = None
        recorded = False
        selection_fields = {"best_validation_step", "best_validation_weights_sha256",
                            "initial_" + self.metric, "best_" + self.metric}
        try:
            with metrics.open("rb") as stream:
                for count, line in enumerate(stream, 1):
                    row = json.loads(line)
                    if (not isinstance(row, dict) or type(row.get("optimizer_step")) is not int
                            or row["optimizer_step"] != count or self._due(count) != (self.metric in row)):
                        raise ValueError("incorrect validation cadence or optimizer step")
                    if self._due(count):
                        latest = _loss(row[self.metric])
                        if latest < winning_loss:
                            winning_step, winning_loss = count, latest
                            digest = None
                    # Older v1 records only carry the actual validation losses.
                    if recorded or not selection_fields.isdisjoint(row):
                        recorded = True
                        actual = row["best_validation_weights_sha256"]
                        if (not isinstance(actual, str) or not SHA256_RE.fullmatch(actual)
                                or type(row["best_validation_step"]) is not int or row["best_validation_step"] != winning_step
                                or _loss(row["best_" + self.metric]) != winning_loss
                                or (count == 1 and _loss(row["initial_" + self.metric]) != initial)
                                or (digest is not None and actual != digest)):
                            raise ValueError("inconsistent validation selection")
                        digest = actual
        except (OSError, KeyError, ValueError) as exc:
            raise TrainingRuntimeError(f"invalid validation history: {exc}") from exc
        if (count != step or winning_step != best["step"] or winning_loss != _loss(best.get("loss"))
                or latest != _loss(last)):
            raise TrainingRuntimeError("best validation recovery evidence differs from committed metrics")
        actual = _fingerprint(best.get("masters"), self.parameters)
        if digest is not None and digest != actual:
            raise TrainingRuntimeError("best validation weights differ from committed metrics")
        self.step, self.best, self.initial, self.last, self._digest = step, best, initial, last, actual
