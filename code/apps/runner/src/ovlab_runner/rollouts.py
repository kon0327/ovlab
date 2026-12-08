"""Deterministic units of work over an existing evaluation plan."""

from dataclasses import dataclass
import re

from ovlab_core.contracts import TaskId

from .errors import RunnerError
from .plan import ExperimentPlan, _hash


@dataclass(frozen=True, slots=True)
class RolloutUnit:
    """One task and a half-open range of global rollout indices."""

    plan_hash: str
    task_id: TaskId
    task_order_index: int
    start_index: int
    stop_index: int

    def __post_init__(self):
        if not isinstance(self.plan_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", self.plan_hash):
            raise RunnerError("rollout unit requires a SHA-256 plan hash")
        if not isinstance(self.task_id, TaskId):
            raise RunnerError("rollout unit requires a typed task ID")
        indices = (self.task_order_index, self.start_index, self.stop_index)
        if any(type(index) is not int or index < 0 for index in indices) or self.stop_index <= self.start_index:
            raise RunnerError("rollout unit indices must describe a nonempty, nonnegative range")

    def validate(self, plan: ExperimentPlan) -> None:
        if self.plan_hash != plan.hash:
            raise RunnerError("rollout unit belongs to another evaluation plan")
        if self.task_order_index >= len(plan.selected_task_ids) or plan.selected_task_ids[self.task_order_index] != self.task_id:
            raise RunnerError("rollout unit task does not match the evaluation plan")
        if self.stop_index > plan.rollout_count_per_task:
            raise RunnerError("rollout unit range exceeds the evaluation plan")

    def canonical(self) -> dict:
        return {
            "schema_version": "ovlab-rollout-unit/v1",
            "plan_hash": self.plan_hash,
            "task_id": str(self.task_id),
            "task_order_index": self.task_order_index,
            "start_index": self.start_index,
            "stop_index": self.stop_index,
        }

    @property
    def unit_id(self) -> str:
        return _hash(self.canonical())


def plan_rollout_units(plan: ExperimentPlan, *, block_size: int) -> tuple[RolloutUnit, ...]:
    """Partition the plan in task and rollout order, independently of placement."""
    if type(block_size) is not int or block_size < 1:
        raise RunnerError("rollout block size must be a positive integer")
    plan_hash = plan.hash
    count = plan.rollout_count_per_task
    return tuple(
        RolloutUnit(plan_hash, task_id, task_order_index, start, min(start + block_size, count))
        for task_order_index, task_id in enumerate(plan.selected_task_ids)
        for start in range(0, count, block_size)
    )
