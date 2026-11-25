"""Runtime bridge to existing neutral metric implementations and config types."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .plugin import MetricDefinition, MetricModuleCompatibilityError, MetricModuleValidationError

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
        from ovlab_metrics.descriptor import MetricDescriptor
        from ovlab_metrics.plugin import EpisodeMetricPlugin

        if not isinstance(definition, MetricDefinition):
            raise MetricModuleValidationError("definition must be a MetricDefinition")
        descriptor = getattr(self.plugin, "descriptor", None)
        if not isinstance(descriptor, MetricDescriptor):
            raise MetricModuleCompatibilityError("metric runtime lacks a canonical MetricDescriptor")
        expected = (definition.metric_id, definition.method_version, definition.unit,
                    frozenset(definition.scopes), definition.optimization_direction)
        actual = (descriptor.metric_id, descriptor.metric_version, descriptor.result_unit,
                  frozenset(scope.value for scope in descriptor.supported_scopes),
                  descriptor.optimization_direction.value)
        if actual != expected:
            raise MetricModuleCompatibilityError("metric runtime identity, method, unit or scopes differ from its control definition")
        if "episode" in definition.scopes and not isinstance(self.plugin, EpisodeMetricPlugin):
            raise MetricModuleCompatibilityError("episode scope requires an EpisodeMetricPlugin")
        if "run" in definition.scopes and not isinstance(self.plugin, RunMetricPlugin):
            raise MetricModuleCompatibilityError("run scope requires a RunMetricPlugin")
