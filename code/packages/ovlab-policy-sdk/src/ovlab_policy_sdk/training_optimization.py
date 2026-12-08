"""Reusable learning-rate schedules and optional PyTorch gradient operations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping


@dataclass(frozen=True, slots=True)
class LearningRateSchedule:
    """Stateless multipliers for one-based optimizer steps."""

    max_steps: int
    schedule: str = "constant"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.0

    def __post_init__(self) -> None:
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if self.schedule not in ("constant", "cosine"):
            raise ValueError("learning-rate schedule must be constant or cosine")
        if type(self.warmup_steps) is not int or not 0 <= self.warmup_steps <= self.max_steps:
            raise ValueError("warmup_steps must be between zero and max_steps")
        if type(self.min_lr_ratio) not in (int, float) or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be between zero and one")
        if self.schedule == "constant" and self.min_lr_ratio != 0:
            raise ValueError("min_lr_ratio applies only to the cosine schedule")

    def document(self) -> dict[str, object]:
        return {
            "max_steps": self.max_steps,
            "lr_schedule": self.schedule,
            "warmup_steps": self.warmup_steps,
            "min_lr_ratio": float(self.min_lr_ratio),
        }

    def factor(self, step: int) -> float:
        if type(step) is not int or not 1 <= step <= self.max_steps:
            raise ValueError("optimizer step must be between one and max_steps")
        if step <= self.warmup_steps:
            return step / self.warmup_steps
        if self.schedule == "constant":
            return 1.0
        progress = (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
        ratio = self.min_lr_ratio
        return ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


@dataclass(frozen=True, slots=True)
class GradientClippingResult:
    """Pre-clipping L2 norms and groups scaled by clipping."""

    gradient_norm: float
    group_norms: Mapping[str, float]
    clipped_groups: tuple[str, ...]


def clip_training_gradients(
    groups: Mapping[str, Iterable[Any]], *, max_norm: float = 1.0, per_group: bool = False,
) -> GradientClippingResult:
    """Clip after gradient accumulation and, when used, AMP unscaling.

    Mapping order preserves the trainer's parameter order in joint clipping.
    Validate every group before applying any per-group scaling.
    """
    import torch

    if type(max_norm) not in (int, float) or max_norm <= 0 or not math.isfinite(max_norm):
        raise ValueError("max_norm must be positive and finite")
    if type(per_group) is not bool:
        raise ValueError("per_group must be a boolean")
    if not groups or any(not isinstance(name, str) or not name for name in groups):
        raise ValueError("gradient groups must have nonempty names")
    parameters = {name: tuple(members) for name, members in groups.items()}
    all_parameters = tuple(parameter for members in parameters.values() for parameter in members)
    if len({id(parameter) for parameter in all_parameters}) != len(all_parameters):
        raise ValueError("each parameter must appear in only one gradient group")

    with torch.no_grad():
        group_norms = {}
        active = []
        for name, members in parameters.items():
            norms = [torch.linalg.vector_norm(parameter.grad.detach()) for parameter in members
                     if parameter.grad is not None]
            if not norms:
                group_norms[name] = 0.0
                continue
            active.append(name)
            norm = torch.linalg.vector_norm(torch.stack([value.to(norms[0].device) for value in norms]))
            group_norms[name] = float(norm)
        if not all(math.isfinite(norm) for norm in group_norms.values()):
            raise RuntimeError("nonfinite gradient norm before clipping")

        if per_group:
            clipped_groups = []
            for name in active:
                norm = torch.nn.utils.clip_grad_norm_(parameters[name], max_norm, error_if_nonfinite=True)
                if bool(max_norm / (norm + 1e-6) < 1):
                    clipped_groups.append(name)
            return GradientClippingResult(math.hypot(*group_norms.values()), group_norms, tuple(clipped_groups))

        norm = torch.nn.utils.clip_grad_norm_(all_parameters, max_norm, error_if_nonfinite=True)
        clipped = tuple(active) if bool(max_norm / (norm + 1e-6) < 1) else ()
        return GradientClippingResult(float(norm), group_norms, clipped)
