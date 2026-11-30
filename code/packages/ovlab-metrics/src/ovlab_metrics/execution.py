"""Generic scoped result scheduling; scientific methods belong to providers."""
from .aggregation import aggregate_episode_results
from .descriptor import MetricScope
from .config import canonical_config, config_hash
from .errors import MetricAggregationError, MetricValidationError
from .plugin import EpisodeMetricPlugin, TaskMetricPlugin
from .results import MetricResult, MetricStatus


def validate_metric_result(result, plugin, context, scope, config):
    """Validate an extension's scientific output before canonical persistence."""
    if not isinstance(result, MetricResult):
        raise MetricValidationError("metric method must return a MetricResult")
    descriptor = plugin.descriptor
    expected = (descriptor.metric_id, descriptor.metric_version, descriptor.result_unit,
                scope, context.run_id, context.task_id,
                context.episode_id if scope is MetricScope.EPISODE else None)
    actual = (result.metric_id, result.metric_version, result.unit, result.scope,
              result.run_id, result.task_id, result.episode_id)
    expected_hash = config_hash(config)
    if (actual != expected or not isinstance(result.scope, MetricScope)
            or scope not in descriptor.supported_scopes
            or not isinstance(result.status, MetricStatus)
            or type(result.sample_count) is not int or result.sample_count < 0
            or result.metric_config_hash != expected_hash
            or config_hash(result.metric_config) != expected_hash
            or result.status is not MetricStatus.AVAILABLE
            and (not isinstance(result.reason, str) or not result.reason.strip())):
        raise MetricValidationError("metric result identity, scope, context or config differs from its selected method")
    return result


def _task_error(plugin, context, config, error):
    descriptor = plugin.descriptor
    return MetricResult(descriptor.metric_id, descriptor.metric_version, MetricScope.TASK,
        MetricStatus.ERROR, None, descriptor.result_unit, 0, context.run_id, context.task_id,
        None, f"{type(error).__name__}: task metric aggregation failed", {},
        canonical_config(config), config_hash(config))


def aggregate_task_metrics(registry, metric_ids, context, episode_results, configurations,
                           *, required_metric_ids=()):
    results = []
    for metric_id in registry.ordered_ids(metric_ids):
        plugin = registry.resolve(metric_id)
        if isinstance(plugin, TaskMetricPlugin):
            source = []
            for dependency in registry.dependencies.get(metric_id, ()):
                candidates = episode_results if dependency.scope == "episode" else results
                source.extend(result for result in candidates
                              if result.metric_id == dependency.metric_id
                              and result.metric_version == dependency.method_version
                              and result.scope.value == dependency.scope)
            config = configurations.get(metric_id, plugin.default_config)
            # The selected method decides how missing input is represented.
            # No metric ID implies an undeclared source or hidden computation.
            try:
                result = plugin.aggregate(context, tuple(source), config)
                validate_metric_result(result, plugin, context, MetricScope.TASK, config)
                if result.status is MetricStatus.ERROR and metric_id in required_metric_ids:
                    raise MetricAggregationError(f"required task metric failed: {metric_id}")
                results.append(result)
            except Exception as exc:
                if metric_id in required_metric_ids:
                    raise
                results.append(_task_error(plugin, context, config, exc))
        elif isinstance(plugin, EpisodeMetricPlugin) and MetricScope.TASK in plugin.descriptor.supported_scopes:
            source = [result for result in episode_results if result.metric_id == metric_id]
            if source:
                try:
                    result = aggregate_episode_results(context, source)
                    config = configurations.get(metric_id, plugin.default_config)
                    results.append(validate_metric_result(result, plugin, context, MetricScope.TASK, config))
                except Exception as exc:
                    if metric_id in required_metric_ids:
                        raise
                    results.append(_task_error(plugin, context,
                        configurations.get(metric_id, plugin.default_config), exc))
    return tuple(results)
