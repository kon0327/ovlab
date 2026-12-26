"""Standard scientific methods, declared without importing numerical runtimes."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import math

from ovlab_metric_sdk.plugin import (
    MetricDefinition, MetricDependency, MetricModule, MetricModuleValidationError, PairedSuccessModule,
    SignalRequirement, TraceFieldRequirement,
)


@dataclass(frozen=True)
class _Specification:
    definition: MetricDefinition
    module: str
    implementation: str
    codec: str = "empty"


_CONFIGS = {
    "empty": {},
    "action_sequence": {"action_source": "applied"},
    "action_modification": {"absolute_tolerance": 1e-6, "relative_tolerance": 1e-5},
    "no_op": {"action_source": "applied", "action_indices": None, "norm_threshold": 1e-4,
              "minimum_consecutive_run_length": 3},
    "flicker": {"action_source": "applied", "activation_threshold": 0.5, "deadband": 0.1,
                "maximum_stable_interval": 2, "minimum_dwell_steps": 1},
    "success_rate": {"aborted_policy_attributable": True},
}


def _schema(codec):
    properties = {}
    for name, default in _CONFIGS[codec].items():
        if name == "action_source":
            properties[name] = {"enum": ["applied", "requested"], "default": default}
        elif name == "action_indices":
            properties[name] = {"type": ["array", "null"], "items": {"type": "integer", "minimum": 0},
                                "uniqueItems": True, "default": None}
        elif type(default) is bool:
            properties[name] = {"type": "boolean", "default": default}
        elif type(default) is int:
            properties[name] = {"type": "integer", "minimum": 2 if name == "minimum_consecutive_run_length" else 1,
                                "default": default}
        else:
            properties[name] = {"type": "number", "minimum": 0, "default": default}
    return {"type": "object", "additionalProperties": False, "properties": properties}


def _definition(metric_id, name, description, unit, *, level="system", direction="none", failure=False,
                scopes=("episode", "task"), fields=(), signals=(), dependencies=(), codec="empty"):
    return MetricDefinition(metric_id, "1.0.0", name, description, scopes, unit,
                            optimization_direction=direction, trace_fields=fields, signals=signals,
                            dependencies=dependencies, config_schema=_schema(codec),
                            metric_level=level, is_failure_indicator=failure)


def _field(name, minimum=0):
    return TraceFieldRequirement(name, minimum_samples=minimum)


def _failure(metric_id, name, description, *, level="action", fields=(), signals=(), codec="empty"):
    return _definition(metric_id, name, description, "ratio", level=level, direction="lower", failure=True,
                       fields=fields, signals=signals, codec=codec)


_SPECIFICATIONS = {
    "task-success": _Specification(
        _definition("task.success", "Task success", "Authoritative benchmark success", "boolean", level="task",
                    direction="higher", fields=(_field("terminal_status"),),
                    signals=(SignalRequirement("benchmark.task_success", "bool", (), ("evaluation_only",)),)),
        "task.success", "TaskSuccessMetric"),
    "task-success-rate": _Specification(
        _definition("task.success_rate", "Task success rate", "Macro task success rate", "ratio", level="task",
                    direction="higher", scopes=("task",), codec="success_rate",
                    dependencies=(MetricDependency("task.success", "episode", "1.0.0"),)),
        "task.success", "TaskSuccessRateMetric", "success_rate"),
    "action-variance": _Specification(
        _definition("action.variance", "Action variance", "Mean population variance across action dimensions",
                    "action_unit_squared", level="action", codec="action_sequence",
                    fields=(_field("executed_actions", 2), _field("action_specification"))),
        "action.metrics", "ActionVarianceMetric", "action_sequence"),
    "action-smoothness-1": _Specification(
        _definition("action.smoothness_1", "Smooth_1", "Mean first command difference norm",
                    "action_unit/control_step", level="action", direction="lower", codec="action_sequence",
                    fields=(_field("executed_actions", 2),)),
        "action.metrics", "Smoothness1Metric", "action_sequence"),
    "action-smoothness-2": _Specification(
        _definition("action.smoothness_2", "Smooth_2", "Mean second command difference norm",
                    "action_unit/control_step^2", level="action", direction="lower", codec="action_sequence",
                    fields=(_field("executed_actions", 3),)),
        "action.metrics", "Smoothness2Metric", "action_sequence"),
    "invalid-prediction-rate": _Specification(
        _failure("failure.invalid_prediction_rate", "Invalid prediction rate", "Non-VALID predictions per stored prediction",
                 level="system", fields=(_field("prediction_validity"),)),
        "failure.metrics", "InvalidPredictionRateMetric"),
    "action-modification-rate": _Specification(
        _failure("failure.action_modification_rate", "Action modification rate", "Requested commands changed before execution",
                 fields=(_field("executed_actions"),), codec="action_modification"),
        "failure.metrics", "ActionModificationRateMetric", "action_modification"),
    "repeated-no-op-rate": _Specification(
        _failure("failure.repeated_no_op_rate", "Repeated no-op rate", "Steps belonging to sufficiently long no-op runs",
                 fields=(_field("executed_actions"),), codec="no_op"),
        "failure.metrics", "RepeatedNoOpRateMetric", "no_op"),
    "gripper-flicker-rate": _Specification(
        _failure("failure.gripper_flicker_rate", "Gripper flicker rate", "Rapid alternating gripper transitions",
                 fields=(_field("executed_actions"),), codec="flicker"),
        "failure.metrics", "GripperFlickerRateMetric", "flicker"),
    "collision-rate": _Specification(
        _failure("failure.collision_rate", "Collision rate", "Explicit semantic collision events per sample",
                 signals=(SignalRequirement("safety.collision_event", "bool", (), ("evaluation_only", "privileged")),)),
        "failure.metrics", "CollisionRateMetric"),
    "inference-latency": _Specification(
        _definition("system.inference_latency", "Inference latency", "Stored internal policy inference duration", "ms",
                    direction="lower", fields=(_field("inference_duration"),)),
        "system.inference_latency", "InferenceLatencyMetric"),
    "episode-length": _Specification(
        _definition("episode.length", "Episode length", "Number of accepted benchmark actions", "control_step"),
        "system.episode", "EpisodeLengthMetric"),
    "control-frequency": _Specification(
        _definition("system.control_frequency", "Control frequency", "Declared action-interface control frequency", "Hz"),
        "system.episode", "ControlFrequencyMetric"),
}


def _normalize(codec, document, path):
    if not isinstance(document, Mapping):
        raise MetricModuleValidationError(f"{path} must be a mapping")
    defaults = _CONFIGS[codec]
    unknown = set(document) - set(defaults)
    if unknown:
        raise MetricModuleValidationError(f"{path} contains unknown settings: {', '.join(sorted(map(str, unknown)))}")
    normalized = {**deepcopy(defaults), **document}
    for name, value in normalized.items():
        if name == "action_source":
            if not isinstance(value, str) or value not in {"applied", "requested"}:
                raise MetricModuleValidationError(f"{path}.{name} must be applied or requested")
        elif name == "action_indices":
            if value is not None:
                if not isinstance(value, (list, tuple)) or any(type(index) is not int or index < 0 for index in value) or len(set(value)) != len(value):
                    raise MetricModuleValidationError(f"{path}.{name} must contain unique non-negative indices or null")
                normalized[name] = list(value)
        elif type(defaults[name]) is bool:
            if type(value) is not bool:
                raise MetricModuleValidationError(f"{path}.{name} must be a boolean")
        elif type(defaults[name]) is int:
            minimum = 2 if name == "minimum_consecutive_run_length" else 1
            if type(value) is not int or value < minimum:
                raise MetricModuleValidationError(f"{path}.{name} must be an integer >= {minimum}")
        else:
            try:
                valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
            except OverflowError:
                valid = False
            if not valid:
                raise MetricModuleValidationError(f"{path}.{name} must be a finite non-negative number")
            normalized[name] = float(value)
    return normalized


class StandardMetricModule(MetricModule):
    def __init__(self, provider_id):
        if provider_id not in _SPECIFICATIONS:
            raise MetricModuleValidationError(f"unknown standard metric provider: {provider_id}")
        self._specification = _SPECIFICATIONS[provider_id]

    def describe(self):
        return self._specification.definition

    def normalize_config(self, document, path):
        return _normalize(self._specification.codec, document, path)

    def create_runtime(self, config):
        from importlib import import_module
        from ovlab_metric_sdk.runtime import MetricRuntime
        from .config import config_from_canonical

        normalized = self.normalize_config(config, "metric settings")
        implementation = getattr(import_module("." + self._specification.module, __package__), self._specification.implementation)
        runtime = MetricRuntime(implementation(), config_from_canonical(self.describe().metric_id, normalized))
        runtime.validate_definition(self.describe())
        return runtime


class StandardTaskSuccessModule(StandardMetricModule, PairedSuccessModule):
    supports_sample_size = True
    supports_noninferiority = True

    def compare_paired_success(self, reference, variant, *, expected_pairs, settings):
        from .paired_success import EpisodeOutcome, compare_paired_success

        return compare_paired_success(
            (EpisodeOutcome(**outcome) for outcome in reference["outcomes"]),
            (EpisodeOutcome(**outcome) for outcome in variant["outcomes"]),
            reference_run_id=reference["run_id"], variant_run_id=variant["run_id"],
            reference_benchmark_plan_id=reference["benchmark_plan_id"],
            variant_benchmark_plan_id=variant["benchmark_plan_id"],
            expected_pairs=expected_pairs, **settings,
        )


for _provider_id in _SPECIFICATIONS:
    _module = StandardTaskSuccessModule if _provider_id == "task-success" else StandardMetricModule
    globals()[_provider_id.replace("-", "_")] = _module(_provider_id)
