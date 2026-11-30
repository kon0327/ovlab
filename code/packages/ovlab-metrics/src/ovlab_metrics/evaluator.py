"""Requirement-aware deterministic offline episode evaluator."""

from ._helpers import episode_result
from .errors import MetricUnavailableError
from .plugin import EpisodeMetricPlugin
from .requirements import resolve_requirements
from .results import MetricStatus
from .descriptor import MetricScope
from .execution import validate_metric_result


class MetricEvaluator:
    def __init__(self, registry, *, strict: bool = False) -> None:
        self.registry = registry
        self.strict = strict

    def evaluate(self, trace, configs=None, *, metric_ids=None):
        configs = configs or {}
        results = []
        for metric_id in self.registry.ordered_ids(metric_ids):
            plugin = self.registry.resolve(metric_id)
            if not isinstance(plugin, EpisodeMetricPlugin):
                continue
            config = configs.get(plugin.descriptor.metric_id, plugin.default_config)
            resolution = resolve_requirements(trace, plugin.requirements)
            if resolution.missing_requirements or resolution.incompatible_requirements:
                reason = "; ".join(resolution.missing_requirements + resolution.incompatible_requirements)
                results.append(
                    episode_result(
                        plugin, trace, config, MetricStatus.UNAVAILABLE, reason=reason,
                        diagnostics={"warnings": resolution.warnings},
                    )
                )
                continue
            if resolution.insufficient_requirements:
                results.append(
                    episode_result(
                        plugin, trace, config, MetricStatus.INSUFFICIENT_DATA,
                        reason="; ".join(resolution.insufficient_requirements),
                    )
                )
                continue
            try:
                dependencies = self.registry.dependencies.get(metric_id, ())
                inputs = tuple(result for dependency in dependencies for result in results
                               if result.metric_id == dependency.metric_id
                               and result.scope.value == dependency.scope
                               and result.metric_version == dependency.method_version)
                if len(inputs) != len(dependencies):
                    raise ValueError("required episode dependency results are missing")
                result = plugin.evaluate_with_results(trace, config, inputs)
                validate_metric_result(result, plugin, trace.episode_context, MetricScope.EPISODE, config)
            except MetricUnavailableError as exc:
                result = episode_result(plugin, trace, config, MetricStatus.UNAVAILABLE, reason=str(exc))
            except Exception as exc:
                if self.strict:
                    raise
                result = episode_result(
                    plugin, trace, config, MetricStatus.ERROR,
                    reason=f"{type(exc).__name__}: metric evaluation failed",
                )
            results.append(result)
        return tuple(sorted(results, key=lambda result: (result.metric_id, result.metric_version)))
