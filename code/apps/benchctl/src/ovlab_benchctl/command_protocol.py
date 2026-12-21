"""Exit codes and JSON messages shared by commands and isolated workers."""

from __future__ import annotations

import json
import sys
from typing import NamedTuple


class CommandResult(NamedTuple):
    value: object
    json_mode: bool
    render: str | None = None


OUTPUT_SCHEMA_VERSION = "ovlab-cli-output/1.0.0"


class CliUsageError(ValueError):
    """Parsed arguments form an invalid command combination."""


class ExitCode:
    SUCCESS = 0
    USAGE = 2
    CONFIGURATION = 3
    POLICY_UNAVAILABLE = 4
    SERVICE = 5
    RUNTIME = 6
    INTEGRITY = 7
    METRICS = 8
    INTERRUPTED = 130


def write_json(command: str, status: str, result=None, errors=()) -> None:
    document = {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "command": command,
        "status": status,
        "result": result,
        "errors": list(errors),
    }
    sys.stdout.write(json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n")


def _error_context(exc: BaseException) -> dict[str, object]:
    context = {}
    for name in (
        "variant", "expected_package", "expected_source", "implementation_status",
        "next_implementation_gate", "node",
    ):
        if hasattr(exc, name):
            context[name] = getattr(exc, name)
    return context


def classify(exc: BaseException) -> tuple[int, str]:
    name = type(exc).__name__
    module = type(exc).__module__
    if name == "KeyboardInterrupt":
        return ExitCode.INTERRUPTED, "interrupted"
    if name == "RolloutWorkersRequired":
        from .rollout_protocol import RolloutWorkersRequired
        return RolloutWorkersRequired.exit_code, "rollout_workers_required"
    if name in {"TrainingPaused", "WorkflowPaused"}:
        from ovlab_policy_sdk.training_resume import PAUSED_EXIT_CODE

        return PAUSED_EXIT_CODE, "training_paused" if name == "TrainingPaused" else "workflow_paused"
    if name == "CliUsageError":
        return ExitCode.USAGE, "usage_error"
    if name == "WorkflowEditorError":
        return ExitCode.RUNTIME, "editor_unavailable"
    if name in {"MetricRecomputationError"}:
        return ExitCode.METRICS, "metric_recomputation_error"
    if name == "ReportingSourceUnavailableError":
        return ExitCode.POLICY_UNAVAILABLE, "source_unavailable"
    if name == "DataSourceUnavailableError":
        return ExitCode.POLICY_UNAVAILABLE, "data_unavailable"
    if name == "RunReferenceUnavailableError":
        return ExitCode.POLICY_UNAVAILABLE, "source_unavailable"
    if name == "RunReferenceAmbiguousError":
        return ExitCode.USAGE, "ambiguous_run_reference"
    if name == "RunReferenceError":
        return ExitCode.INTEGRITY, "run_reference_error"
    if name == "DataSafetyError":
        return ExitCode.INTEGRITY, "data_safety_error"
    if name == "DataManagementError":
        return ExitCode.RUNTIME, "data_management_error"
    if name == "ReportingRendererError":
        return ExitCode.RUNTIME, "report_renderer_error"
    if name in {"DatasetIntegrityError", "CheckpointBundleError"}:
        return ExitCode.INTEGRITY, "artifact_integrity_error"
    if name in {"DatasetRequestError", "TrainingProfileError", "CheckpointExportError"}:
        return ExitCode.CONFIGURATION, "configuration_error"
    if name in {"DatasetUnavailableError"}:
        return ExitCode.POLICY_UNAVAILABLE, "dataset_unavailable"
    if name in {"DatasetInterruptedError", "TrainingInterruptedError"}:
        return ExitCode.INTERRUPTED, "interrupted"
    if name.startswith("Training"):
        return ExitCode.RUNTIME, "training_error"
    if name in {"RunIntegrityError", "ArtifactError", "ExperimentIntegrityError"}:
        return ExitCode.INTEGRITY, "run_integrity_error"
    from ovlab_policy_sdk.plugin import PolicyPluginUnavailableError
    if isinstance(exc, PolicyPluginUnavailableError):
        return ExitCode.POLICY_UNAVAILABLE, "policy_unavailable"
    if name.startswith("RemotePolicy") or name in {"ContractCompatibilityError", "ConnectionError"}:
        return ExitCode.SERVICE, "service_or_capability_error"
    if name.startswith("Config") or name in {"StrictYamlError", "ResolvedConfigWriteError", "ExperimentSpecError", "ReportSelectionError", "ReportModuleCompatibilityError", "ReportModuleValidationError", "MetricModuleCompatibilityError", "MetricModuleValidationError"}:
        return ExitCode.CONFIGURATION, "configuration_error"
    if "benchmark" in module or name in {"ExperimentExecutionError", "RunnerLifecycleError"}:
        return ExitCode.RUNTIME, "runtime_error"
    return ExitCode.RUNTIME, "runtime_error"


def write_failure(command: str, exc: BaseException, *, json_mode: bool,
                  worker: str | None = None) -> int:
    """Emit one failure envelope. Worker launches also log to stderr."""
    code, category = classify(exc)
    interrupted = isinstance(exc, KeyboardInterrupt)
    message = "operation interrupted" if interrupted else str(exc)
    if json_mode:
        error = {
            "code": category, "type": type(exc).__name__, "message": message,
            "context": {} if worker or interrupted else _error_context(exc),
        }
        write_json(command, "error", errors=(error,))
    if worker or not json_mode:
        prefix = "" if interrupted else f"{worker or category}: "
        sys.stderr.write(f"ovlab: {prefix}{message}\n")
    return code
