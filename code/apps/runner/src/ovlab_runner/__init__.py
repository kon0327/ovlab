"""Lazy public execution/artifact API; imports load only their requested owner."""
from importlib import import_module

_EXPORTS = {
    'ReportPublisher': ('.report_publication', 'ReportPublisher'),
    'verify_report': ('.report_verification', 'verify_report'),
    'ActionExecutionMode': ('.plan', 'ActionExecutionMode'),
    'ActionExecutionPolicy': ('.plan', 'ActionExecutionPolicy'),
    'ArtifactError': ('.errors', 'ArtifactError'),
    'ArtifactStoreSettings': ('.plan', 'ArtifactStoreSettings'),
    'ConnectionError': ('.errors', 'ConnectionError'),
    'ConnectionReport': ('.connection', 'ConnectionReport'),
    'DeterministicClock': ('.lifecycle', 'DeterministicClock'),
    'EpisodeErrorPolicy': ('.plan', 'EpisodeErrorPolicy'),
    'EpisodeRecorder': ('.recorder', 'EpisodeRecorder'),
    'ExperimentExecutionError': ('.errors', 'ExperimentExecutionError'),
    'ExperimentPlan': ('.plan', 'ExperimentPlan'),
    'ExperimentRunner': ('.runner', 'ExperimentRunner'),
    'FilesystemRolloutUnitStore': ('.artifacts.rollout_units', 'FilesystemRolloutUnitStore'),
    'FilesystemRunArtifactStore': ('.artifacts', 'FilesystemRunArtifactStore'),
    'InMemoryRunArtifactStore': ('.artifacts', 'InMemoryRunArtifactStore'),
    'MetricAvailabilityPolicy': ('.plan', 'MetricAvailabilityPolicy'),
    'MetricRecomputationError': ('.offline_metrics', 'MetricRecomputationError'),
    'ProvenanceSnapshot': ('.provenance', 'ProvenanceSnapshot'),
    'RecorderError': ('.errors', 'RecorderError'),
    'RecorderState': ('.lifecycle', 'RecorderState'),
    'ReportingRendererError': ('.errors', 'ReportingRendererError'),
    'ReportingSourceUnavailableError': ('.errors', 'ReportingSourceUnavailableError'),
    'RolloutUnit': ('.rollouts', 'RolloutUnit'),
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
    'inspect_run': ('.inspection', 'inspect_run'),
    'plan_rollout_units': ('.rollouts', 'plan_rollout_units'),
    'preflight_components': ('.connection', 'preflight_components'),
    'recompute_run_metrics': ('.offline_metrics', 'recompute_run_metrics'),
    'regenerate_report': ('.reporting', 'regenerate_report'),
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
