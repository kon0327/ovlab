"""Report module SDK with lazy runtime imports and no implementation dependencies."""
from importlib import import_module

_EXPORTS = {
    "AssetDefinition": "plugin",
    "ReportDefinition": "plugin",
    "ReportMetricRequirement": "plugin",
    "ReportModule": "plugin",
    "ReportModuleCompatibilityError": "plugin",
    "ReportModuleValidationError": "plugin",
    "ReportProfile": "plugin",
    "CanonicalRunView": "runtime",
    "ReportFile": "runtime",
    "ReportOutput": "runtime",
    "ReportRequest": "runtime",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
