"""Metric module SDK; importing control contracts needs only Python's standard library."""
from importlib import import_module

_EXPORTS = {
    "MetricDefinition": "plugin",
    "MetricDependency": "plugin",
    "MetricModule": "plugin",
    "MetricModuleCompatibilityError": "plugin",
    "MetricModuleValidationError": "plugin",
    "PairedSuccessModule": "plugin",
    "SignalRequirement": "plugin",
    "TraceFieldRequirement": "plugin",
    "MetricRuntime": "runtime",
    "RunMetricPlugin": "runtime",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
