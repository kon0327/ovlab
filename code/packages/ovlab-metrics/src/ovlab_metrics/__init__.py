"""Neutral metric evaluation services; implementations belong to selected modules."""
from importlib import import_module

_EXPORTS = {
    "episode_result": "_helpers", "available": "_helpers",
    "aggregate_episode_results": "aggregation", "aggregate_results_by_task": "aggregation",
    "canonical_config": "config", "config_hash": "config",
    "MetricDescriptor": "descriptor", "MetricLevel": "descriptor", "MetricScope": "descriptor",
    "OptimizationDirection": "descriptor", "MetricEvaluator": "evaluator",
    "EpisodeMetricPlugin": "plugin", "TaskMetricPlugin": "plugin", "MetricRegistry": "registry",
    "MetricRequirements": "requirements", "MinimumSampleRequirement": "requirements",
    "RequirementResolution": "requirements", "SignalRequirement": "requirements",
    "TraceField": "requirements", "TraceFieldRequirement": "requirements",
    "resolve_requirements": "requirements", "MetricResult": "results", "MetricStatus": "results",
    "MetricSummary": "results", "MetricUnavailableError": "errors",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
