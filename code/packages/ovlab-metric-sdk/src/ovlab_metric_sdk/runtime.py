"""Runtime bridge to existing neutral metric implementations and config types."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .definitions import MetricDefinition, MetricModuleCompatibilityError, MetricModuleValidationError

if TYPE_CHECKING:
    from ovlab_core.contracts import RunContext
    from ovlab_metrics import MetricDescriptor, MetricResult
    from ovlab_metrics.plugin import EpisodeMetricPlugin, TaskMetricPlugin


class RunMetricPlugin(ABC):
    """Aggregate explicitly selected scoped results into a canonical run result.

    Uses the existing canonical descriptor/result authority. The orchestrator
    owns dependency ordering and supplies only declared dependency results.
    """

    descriptor: MetricDescriptor
    default_config = None

    @abstractmethod
    def aggregate(self, run_context: RunContext, metric_results, config) -> MetricResult: ...


@dataclass(frozen=True, slots=True)
class MetricRuntime:
    """A selected metric implementation and its decoded, provider-owned config.

    The evaluator continues to use ``ovlab_metrics``' result/interface authority.
    Runtime implementations must implement that interface; the SDK deliberately
    does not define a competing result DTO or import an algorithm registry.
    """

    plugin: EpisodeMetricPlugin | TaskMetricPlugin | RunMetricPlugin
    config: object

    def __post_init__(self):
        from ovlab_metrics.plugin import EpisodeMetricPlugin, TaskMetricPlugin

        if not isinstance(self.plugin, (EpisodeMetricPlugin, TaskMetricPlugin, RunMetricPlugin)):
            raise MetricModuleValidationError("runtime plugin must implement a neutral metric interface")

    def validate_definition(self, definition: MetricDefinition) -> None:
        """Reject a runtime that does not implement its selected control header.

        Invoke this after the explicit runtime factory, before metric execution.
        The runtime preflight still validates actual trace/signal capabilities.
        """
        from ovlab_metrics.descriptor import MetricDescriptor, MetricLevel, OptimizationDirection
        from ovlab_metrics.plugin import EpisodeMetricPlugin, TaskMetricPlugin

        if not isinstance(definition, MetricDefinition):
            raise MetricModuleValidationError("definition must be a MetricDefinition")
        descriptor = getattr(self.plugin, "descriptor", None)
        if not isinstance(descriptor, MetricDescriptor):
            raise MetricModuleCompatibilityError("metric runtime lacks a canonical MetricDescriptor")
        if (not isinstance(descriptor.metric_level, MetricLevel)
                or not isinstance(descriptor.optimization_direction, OptimizationDirection)
                or type(descriptor.is_failure_indicator) is not bool):
            raise MetricModuleCompatibilityError("metric runtime has invalid canonical taxonomy")
        expected = (definition.metric_id, definition.method_version, definition.unit,
                    frozenset(definition.scopes), definition.optimization_direction,
                    definition.metric_level, definition.is_failure_indicator)
        actual = (descriptor.metric_id, descriptor.metric_version, descriptor.result_unit,
                  frozenset(scope.value for scope in descriptor.supported_scopes),
                  descriptor.optimization_direction.value, descriptor.metric_level.value,
                  descriptor.is_failure_indicator)
        if actual != expected:
            raise MetricModuleCompatibilityError("metric runtime identity, method, unit, scopes or taxonomy differ from its control definition")
        is_episode = isinstance(self.plugin, EpisodeMetricPlugin)
        is_task = isinstance(self.plugin, TaskMetricPlugin)
        is_run = isinstance(self.plugin, RunMetricPlugin)
        if sum((is_episode, is_task, is_run)) != 1:
            raise MetricModuleCompatibilityError("metric runtime must implement exactly one scoped method interface")
        if "episode" in definition.scopes and not is_episode:
            raise MetricModuleCompatibilityError("episode scope requires an EpisodeMetricPlugin")
        if is_episode and ("episode" not in definition.scopes or "run" in definition.scopes):
            raise MetricModuleCompatibilityError("episode runtime must declare episode scope and may add generic task summaries")
        if is_task and set(definition.scopes) != {"task"}:
            raise MetricModuleCompatibilityError("task runtime must declare task scope only")
        if "run" in definition.scopes and not is_run:
            raise MetricModuleCompatibilityError("run scope requires a RunMetricPlugin")
        if is_run and set(definition.scopes) != {"run"}:
            raise MetricModuleCompatibilityError("run runtime must declare run scope only")
        self._validate_requirements(definition)

    def _validate_requirements(self, definition):
        import numpy as np
        from ovlab_metrics.requirements import MetricRequirements

        requirements = getattr(self.plugin, "requirements", MetricRequirements())
        if not isinstance(requirements, MetricRequirements):
            raise MetricModuleCompatibilityError("metric runtime lacks canonical requirements")
        try:
            expected_fields = {item.field: item.required for item in definition.trace_fields}
            actual_fields = {item.field.value: item.required for item in requirements.fields}
            expected_minimum = {item.field: item.minimum_samples for item in definition.trace_fields if item.minimum_samples}
            actual_minimum = {item.source.value: item.minimum for item in requirements.minimum_samples}
            expected_signals = {
                item.name: (np.dtype(item.dtype), item.shape, frozenset(item.allowed_access), item.required)
                for item in definition.signals
            }
            actual_signals = {
                item.name: (np.dtype(item.expected_dtype), item.expected_shape,
                            frozenset(value.value for value in item.allowed_access), item.required)
                for item in requirements.signals
            }
        except (AttributeError, TypeError, ValueError) as exc:
            raise MetricModuleCompatibilityError("metric runtime/control requirement declaration is invalid") from exc
        if (expected_fields != actual_fields or expected_minimum != actual_minimum
                or expected_signals != actual_signals
                or len(actual_fields) != len(requirements.fields)
                or len(actual_signals) != len(requirements.signals)
                or len(actual_minimum) != len(requirements.minimum_samples)):
            raise MetricModuleCompatibilityError("metric runtime requirements differ from its control definition")
