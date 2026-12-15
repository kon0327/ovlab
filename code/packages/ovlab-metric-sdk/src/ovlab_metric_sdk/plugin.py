"""Standard-library-only metric module control contracts.

Scientific result DTOs remain owned by ``ovlab_metrics``. These immutable
declarations allow validation before importing a selected runtime implementation.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import re
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime import MetricRuntime


class MetricModuleValidationError(ValueError):
    """A module declaration or owned configuration is invalid."""


class MetricModuleCompatibilityError(ValueError):
    """A valid selection cannot satisfy the module's declared contract."""


_SCOPES = frozenset({"episode", "task", "run"})
_ACCESS = frozenset({"policy_visible", "evaluation_only", "privileged"})
_TRACE_FIELDS = frozenset({
    "executed_actions", "action_specification", "policy_predictions",
    "prediction_validity", "inference_duration", "terminal_status", "step_timestamps",
})


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise MetricModuleValidationError(f"{name} must be a non-empty string")


def _identifier(value, name):
    _text(value, name)
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) is None:
        raise MetricModuleValidationError(f"{name} must be a portable identifier")


def _freeze(value, name="configuration"):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise MetricModuleValidationError(f"{name} keys must be strings")
        return MappingProxyType({key: _freeze(item, name) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item, name) for item in value)
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise MetricModuleValidationError(f"{name} must contain finite JSON values")


def _choices(values, name, allowed):
    if not isinstance(values, (list, tuple)):
        raise MetricModuleValidationError(f"{name} must be a sequence")
    values = tuple(values)
    if not values or any(not isinstance(value, str) or value not in allowed for value in values) or len(set(values)) != len(values):
        raise MetricModuleValidationError(f"{name} must contain unique supported values")
    return values


@dataclass(frozen=True, slots=True)
class TraceFieldRequirement:
    field: str
    required: bool = True
    minimum_samples: int = 0

    def __post_init__(self):
        if not isinstance(self.field, str) or self.field not in _TRACE_FIELDS:
            raise MetricModuleValidationError(f"unknown trace field {self.field!r}")
        if type(self.required) is not bool:
            raise MetricModuleValidationError("required must be a boolean")
        if type(self.minimum_samples) is not int or self.minimum_samples < 0:
            raise MetricModuleValidationError("minimum_samples must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class SignalRequirement:
    name: str
    dtype: str
    shape: tuple[int, ...]
    allowed_access: tuple[str, ...]
    required: bool = True

    def __post_init__(self):
        _text(self.name, "signal name")
        _text(self.dtype, "signal dtype")
        # NumPy dtype equivalence is checked by the runtime/preflight adapter.
        if not isinstance(self.shape, (list, tuple)):
            raise MetricModuleValidationError("signal shape must be a sequence")
        shape = tuple(self.shape)
        if any(type(size) is not int or size < 0 for size in shape):
            raise MetricModuleValidationError("signal shape dimensions must be non-negative integers")
        if type(self.required) is not bool:
            raise MetricModuleValidationError("required must be a boolean")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "allowed_access", _choices(self.allowed_access, "allowed_access", _ACCESS))


@dataclass(frozen=True, slots=True)
class MetricDependency:
    """A result consumed from another explicitly selected metric provider."""

    metric_id: str
    scope: str
    method_version: str

    def __post_init__(self):
        _identifier(self.metric_id, "dependency metric_id")
        _text(self.method_version, "dependency method_version")
        if not isinstance(self.scope, str) or self.scope not in _SCOPES:
            raise MetricModuleValidationError("dependency scope must be episode, task or run")


@dataclass(frozen=True, slots=True)
class MetricDefinition:
    metric_id: str
    method_version: str
    display_name: str
    description: str
    scopes: tuple[str, ...]
    unit: str
    optimization_direction: str = "none"
    trace_fields: tuple[TraceFieldRequirement, ...] = ()
    signals: tuple[SignalRequirement, ...] = ()
    dependencies: tuple[MetricDependency, ...] = ()
    config_schema: Mapping = field(default_factory=dict)
    metric_level: str = "system"
    is_failure_indicator: bool = False

    def __post_init__(self):
        _identifier(self.metric_id, "metric_id")
        for name in ("method_version", "display_name", "description"):
            _text(getattr(self, name), name)
        if not isinstance(self.unit, str):
            raise MetricModuleValidationError("unit must be a string")
        if not isinstance(self.optimization_direction, str) or self.optimization_direction not in {"none", "higher", "lower"}:
            raise MetricModuleValidationError("unknown optimization_direction")
        if not isinstance(self.metric_level, str) or self.metric_level not in {"task", "action", "system"}:
            raise MetricModuleValidationError("unknown metric_level")
        if type(self.is_failure_indicator) is not bool:
            raise MetricModuleValidationError("is_failure_indicator must be a boolean")
        object.__setattr__(self, "scopes", _choices(self.scopes, "scopes", _SCOPES))
        for name, expected, identity in (
            ("trace_fields", TraceFieldRequirement, lambda item: item.field),
            ("signals", SignalRequirement, lambda item: item.name),
            ("dependencies", MetricDependency, lambda item: (item.metric_id, item.scope)),
        ):
            declared = getattr(self, name)
            if not isinstance(declared, (list, tuple)):
                raise MetricModuleValidationError(f"{name} must be a sequence")
            values = tuple(declared)
            if any(not isinstance(item, expected) for item in values):
                raise MetricModuleValidationError(f"{name} contains an invalid declaration")
            if len({identity(item) for item in values}) != len(values):
                raise MetricModuleValidationError(f"{name} contains duplicate declarations")
            object.__setattr__(self, name, values)
        if not isinstance(self.config_schema, Mapping):
            raise MetricModuleValidationError("config_schema must be a mapping")
        object.__setattr__(self, "config_schema", _freeze(self.config_schema, "config_schema"))


class MetricModule(ABC):
    """Stateless provider control hooks and an explicitly invoked runtime factory.

    ``describe`` and ``normalize_config`` may not acquire resources, initialize
    native/model runtimes, or import them. The orchestrator hashes the normalized
    finite JSON config. Explicit runtime hooks may import runtime dependencies.
    The API version is independent of the metric's scientific method version.
    """

    api_version = "1"

    @abstractmethod
    def describe(self) -> MetricDefinition: ...

    @abstractmethod
    def normalize_config(self, document: Mapping, path: str) -> Mapping: ...

    @abstractmethod
    def create_runtime(self, config: Mapping) -> MetricRuntime: ...


class PairedSuccessModule(MetricModule):
    """Optional cross-run capability with a caller-verified benchmark plan.

    Each input has ``run_id``, ``benchmark_plan_id`` and ``outcomes``. Every
    outcome has ``task_id``, ``rollout_index``, ``episode_seed``,
    ``initial_state_id`` and authoritative boolean ``success``. The caller
    supplies the intended pair roster independently of the observed outcomes.
    """

    supports_sample_size = False

    @abstractmethod
    def compare_paired_success(self, reference: Mapping, variant: Mapping, *, expected_pairs,
                               settings: Mapping) -> Mapping: ...
