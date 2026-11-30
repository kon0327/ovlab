"""Lazy public execution/artifact API; imports load only their requested owner."""
from importlib import import_module

_EXPORTS = {
    'ActionExecutionMode': ('.plan', 'ActionExecutionMode'),
    'ActionExecutionPolicy': ('.plan', 'ActionExecutionPolicy'),
    'ArtifactError': ('.errors', 'ArtifactError'),
    'ArtifactStoreSettings': ('.plan', 'ArtifactStoreSettings'),
    'AutomaticDerivedReporter': ('.derived', 'AutomaticDerivedReporter'),
    'ConnectionError': ('.errors', 'ConnectionError'),
    'ConnectionReport': ('.connection', 'ConnectionReport'),
    'DerivedReportEngine': ('.derived', 'DerivedReportEngine'),
    'DeterministicClock': ('.lifecycle', 'DeterministicClock'),
    'EpisodeErrorPolicy': ('.plan', 'EpisodeErrorPolicy'),
    'EpisodeRecorder': ('.recorder', 'EpisodeRecorder'),
    'ExperimentExecutionError': ('.errors', 'ExperimentExecutionError'),
    'ExperimentPlan': ('.plan', 'ExperimentPlan'),
    'ExperimentRunner': ('.runner', 'ExperimentRunner'),
    'ExportEngine': ('.exports', 'ExportEngine'),
    'FilesystemRunArtifactStore': ('.artifacts', 'FilesystemRunArtifactStore'),
    'InMemoryRunArtifactStore': ('.artifacts', 'InMemoryRunArtifactStore'),
    'MetricAvailabilityPolicy': ('.plan', 'MetricAvailabilityPolicy'),
    'MetricRecomputationError': ('.offline_metrics', 'MetricRecomputationError'),
    'ProvenanceSnapshot': ('.provenance', 'ProvenanceSnapshot'),
    'RecorderError': ('.errors', 'RecorderError'),
    'RecorderState': ('.lifecycle', 'RecorderState'),
    'ReportProfile': ('.derived', 'ReportProfile'),
    'ReportingRendererError': ('.errors', 'ReportingRendererError'),
    'ReportingSourceUnavailableError': ('.errors', 'ReportingSourceUnavailableError'),
    'RunArtifactStore': ('.artifacts', 'RunArtifactStore'),
    'RunConfigurationSnapshot': ('.configuration', 'RunConfigurationSnapshot'),
    'RunIntegrityError': ('.inspection', 'RunIntegrityError'),
    'RunnerError': ('.errors', 'RunnerError'),
    'RunnerLifecycleError': ('.errors', 'RunnerLifecycleError'),
    'RunnerState': ('.lifecycle', 'RunnerState'),
    'StaticProvenanceProvider': ('.provenance', 'StaticProvenanceProvider'),
    'SystemClock': ('.lifecycle', 'SystemClock'),
    'TraceCodec': ('.artifacts', 'TraceCodec'),
    'TraceRecordingPolicy': ('.plan', 'TraceRecordingPolicy'),
    'TrainingDerivedReportEngine': ('.training_derived', 'TrainingDerivedReportEngine'),
    'TrainingInteractiveReportEngine': ('.unified_reports', 'TrainingInteractiveReportEngine'),
    'UnifiedInteractiveReportEngine': ('.unified_reports', 'UnifiedInteractiveReportEngine'),
    'build_report_model': ('.derived', 'build_report_model'),
    'build_training_performance_model': ('.training_derived', 'build_training_performance_model'),
    'builtin_profile': ('.derived', 'builtin_profile'),
    'inspect_run': ('.inspection', 'inspect_run'),
    'preflight_components': ('.connection', 'preflight_components'),
    'recompute_run_metrics': ('.offline_metrics', 'recompute_run_metrics'),
    'regenerate_report': ('.reporting', 'regenerate_report'),
    'report_profiles': ('.derived', 'report_profiles'),
    'validate_export_spec': ('.exports', 'validate_export_spec'),
    'verify_run': ('.inspection', 'verify_run'),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
