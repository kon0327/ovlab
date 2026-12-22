"""A mission runs one policy episode. Its chunk queue never crosses a mission boundary."""

from __future__ import annotations

from concurrent.futures import Executor, Future
from dataclasses import dataclass, field
import time

import numpy as np

from ovlab_core.contracts import (
    ActionPrediction, EpisodeContext, EpisodeTerminalStatus, EpisodeTrace, ExecutedAction,
    Instruction, InstructionId, InstructionSource, ObservationRequirements, PolicyCapabilities,
    PolicyObservation, PredictionId, PredictionValidity, SignalAccess, SignalValue, StepContext, StepId,
)
from ovlab_policy_sdk import PolicyAdapter

from .simulator import Simulator


def user_instruction(mission, text, previous=None):
    if not isinstance(text, str) or not text.strip() or len(text) > 1024:
        raise ValueError("Provide a mission instruction of 1–1024 characters")
    return Instruction(InstructionId(f"{mission}:user:{time.monotonic_ns()}"), text.strip(),
                       time.time_ns(), InstructionSource.USER, previous)


def task_instruction(event):
    """Compile the Playground task for RPC 2.0, which requires benchmark authority.

    The user event remains intact in the local timeline. Give the effective
    task a separate ID and chain, including when several edits are queued.
    """
    def task_id(value):
        return InstructionId(f"playground:{value}") if value else None

    return Instruction(task_id(event.instruction_id), event.text, event.timestamp_ns,
                       InstructionSource.BENCHMARK, task_id(event.supersedes))


@dataclass
class Mission:
    context: EpisodeContext
    start_snapshot: str
    scene: dict
    limit: int
    goal: str | None
    instructions: list[Instruction]
    changes: list[dict] = field(default_factory=list)
    steps: list[StepContext] = field(default_factory=list)
    predictions: list[ActionPrediction] = field(default_factory=list)
    executed: list[ExecutedAction] = field(default_factory=list)
    chunks: list[dict] = field(default_factory=list)
    held_commands: list[np.ndarray] = field(default_factory=list)
    interventions: list[dict] = field(default_factory=list)
    pending: tuple[Future, StepContext, Instruction] | None = None
    cursor: int = 0

    def __post_init__(self):
        self.changes.append({"requested_step": 0, "effective_step": None, "flush": False})

    @property
    def remaining(self):
        if not self.predictions:
            return np.empty((0, 0), dtype=np.float32)
        return self.predictions[-1].actions[self.cursor:]

    def revise(self, text, flush):
        if type(flush) is not bool:
            raise ValueError("flush must be boolean")
        previous = self.instructions[-1]
        event = user_instruction(self.context.episode_id, text, previous.instruction_id)
        self.instructions.append(event)
        self.changes.append({"requested_step": len(self.steps), "effective_step": None, "flush": flush})
        if flush and self.predictions:
            self.cursor = self.predictions[-1].horizon

    def moved(self, item):
        self.interventions.append({"step": len(self.steps), "timestamp_ns": time.time_ns(),
                                   "id": item["id"], "pose": item["pose"]})
        if self.predictions:
            self.cursor = self.predictions[-1].horizon

    def advance(self, simulator: Simulator, policy: PolicyAdapter | None, worker: Executor | None = None):
        """Return False while waiting for inference. Physics stays on the owner thread."""
        context = self.context
        index = len(self.steps)
        # A revision can supersede an in-flight request without advancing
        # physics. RPC 2.0 requires a fresh ID even at the same control index.
        revision = len(self.instructions) + len(self.interventions)
        request_id = StepId(f"{context.episode_id}:step:{index}:revision:{revision}")
        step = StepContext(context.run_id, context.task_id, context.episode_id, request_id, index, time.time_ns())
        if policy is None:
            # Zero OSC delta holds the current target. No image sampling,
            # prediction, or invented policy events in a physics-only run.
            command = np.zeros(simulator.capabilities.action_spec.dimension, dtype=np.float32)
            simulator.advance(command)
            self.steps.append(step)
            self.held_commands.append(command)
            return True
        if not len(self.remaining):
            event = self.instructions[-1]
            task = task_instruction(event)
            if self.pending is not None:
                future, request_step, requested = self.pending
                if not future.done():
                    return False
                self.pending = None
                prediction = future.result()
                if requested != event or request_step.step_id != request_id:
                    # The operator changed the task or the scene during inference.
                    # Don't count or execute an obsolete chunk.
                    return False
                step = request_step
            elif isinstance(policy, MotionPreview):
                prediction = policy.predict(PolicyObservation(step.step_id, step.timestamp_ns, task))
            else:
                observation = simulator.observe(step.step_id, task, step.timestamp_ns)
                if worker is not None:
                    self.pending = (worker.submit(policy.predict, observation), step, event)
                    return False
                prediction = policy.predict(observation)
            if prediction.step_id != step.step_id or prediction.validity != PredictionValidity.VALID:
                raise ValueError("Invalid or stale policy prediction")
            if not np.isfinite(prediction.actions).all():
                raise ValueError("Non-finite action")
            self.predictions.append(prediction)
            self.cursor = 0
            if self.changes[-1]["effective_step"] is None:
                self.changes[-1]["effective_step"] = index
            self.chunks.append({
                "prediction_id": str(prediction.prediction_id), "step": index,
                "instruction_id": str(event.instruction_id), "task_instruction_id": str(task.instruction_id),
                "inference_ms": prediction.inference_duration_ns / 1e6,
                "actions": prediction.actions.tolist(),
            })
        prediction = self.predictions[-1]
        action = prediction.actions[self.cursor]
        # A prediction belongs to this step even when the simulator rejects
        # the command. Count only completed actions in the lite record.
        self.steps.append(step)
        simulator.advance(action)
        self.executed.append(ExecutedAction(prediction.prediction_id, step.step_id, self.cursor,
                                            action, action, time.time_ns()))
        self.cursor += 1
        return True

    def timeline(self):
        return [{"instruction_id": str(item.instruction_id), "text": item.text, "source": item.source.value,
                 "supersedes": str(item.supersedes) if item.supersedes else None,
                 "timestamp_ns": item.timestamp_ns, **change}
                for item, change in zip(self.instructions, self.changes)]

    def live(self):
        times = [chunk["inference_ms"] for chunk in self.chunks]
        median, p95 = np.percentile(times, [50, 95]).tolist() if times else (None, None)
        return {"steps": len(self.executed) + len(self.held_commands), "max_steps": self.limit, "predictions": len(times),
                "interventions": len(self.interventions),
                "instruction_changes": len(self.changes) - 1, "latency_p50_ms": median, "latency_p95_ms": p95,
                "duration_s": (time.time_ns() - self.instructions[0].timestamp_ns) / 1e9}

    def trace(self, outcome, source):
        status = {"success": EpisodeTerminalStatus.SUCCESS, "failure": EpisodeTerminalStatus.FAILURE,
                  "timeout": EpisodeTerminalStatus.TIME_LIMIT, "stopped": EpisodeTerminalStatus.ABORTED,
                  "error": EpisodeTerminalStatus.ABORTED}[outcome]
        end = time.time_ns()
        signals = ()
        if source == "predicate":
            signals = (SignalValue("benchmark.task_success", outcome == "success", end, "playground",
                                   access=SignalAccess.EVALUATION_ONLY),)
        return EpisodeTrace(self.context, tuple(self.steps), (), tuple(self.instructions),
                            tuple(self.predictions), tuple(self.executed), signals, status,
                            self.instructions[0].timestamp_ns, end)


class MotionPreview(PolicyAdapter):
    """Explicit, deterministic OSC motion for exercising the UI without model weights."""

    def __init__(self, spec):
        super().__init__()
        self.spec = spec

    def _initialize(self, run_context):
        return PolicyCapabilities(
            "Motion preview", "1", self.spec.contract_version,
            ObservationRequirements(),
            self.spec.action_spec, False, True, 8, 8, True, True, False,
        )

    def _reset_episode(self, episode_context):
        self.index = 0

    def _predict(self, observation):
        start = time.perf_counter_ns()
        phase = self.index * np.pi / 4
        direction = 1 if observation.instruction.supersedes is None else -1
        actions = np.tile([0.13 * np.cos(phase), direction * 0.13 * np.sin(phase), 0, 0, 0, 0, -1],
                          (8, 1)).astype(np.float32)
        self.index += 1
        return ActionPrediction(PredictionId(f"{observation.step_id}:preview"), observation.step_id,
                                actions, self.spec.action_spec, time.time_ns(), time.perf_counter_ns() - start, 8)

    def _close(self):
        pass
