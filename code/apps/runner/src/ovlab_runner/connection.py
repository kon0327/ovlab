"""Benchmark-policy connection and metric preflight."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ovlab_core import CompatibilityReport, negotiate_capabilities
from ovlab_core.contracts import Metadata, normalize_metadata
from ovlab_core.policy_evidence import validate_policy_evidence

from .errors import ConnectionError
from .plan import MetricAvailabilityPolicy


def policy_runtime_details(capabilities):
    """Return the runtime observations duplicated in rollout unit evidence."""
    if not isinstance(capabilities, Mapping):
        raise ValueError("policy capabilities must be a mapping")
    if not isinstance(capabilities.get("rollout_observations", {}), Mapping):
        raise ValueError("rollout_observations must be a mapping")
    if "rollout_evidence" in capabilities:
        return validate_policy_evidence(capabilities["rollout_evidence"])
    return None


def worker_policy_evidence(runtime):
    """Check the duplicated worker record against the negotiated capabilities."""
    capabilities = runtime["connection_metadata"]["policy_capabilities"]
    evidence = policy_runtime_details(capabilities)
    if ("policy_runtime" in runtime) != (evidence is not None) or runtime.get("policy_runtime") != evidence:
        raise ValueError("stored policy runtime differs from its capabilities")
    return evidence


@dataclass(frozen=True, slots=True)
class ConnectionReport:
    benchmark_name: str
    benchmark_version: str
    policy_name: str
    policy_version: str
    contract_version: str
    compatibility_report: CompatibilityReport
    selected_tasks: tuple
    enabled_metric_descriptors: tuple
    required_metric_ids: tuple[str, ...]
    statically_available_metric_ids: tuple[str, ...]
    potentially_unavailable_metric_ids: tuple[str, ...]
    plan_hash: str
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "selected_tasks", tuple(self.selected_tasks))
        object.__setattr__(self, "enabled_metric_descriptors", tuple(self.enabled_metric_descriptors))
        object.__setattr__(self, "required_metric_ids", tuple(self.required_metric_ids))
        object.__setattr__(self, "statically_available_metric_ids", tuple(self.statically_available_metric_ids))
        object.__setattr__(self, "potentially_unavailable_metric_ids", tuple(self.potentially_unavailable_metric_ids))
        object.__setattr__(self, "metadata", normalize_metadata(self.metadata, type(self).__name__))


def connect_components(plan, benchmark, policy, metric_registry) -> ConnectionReport:
    metric_registry.ordered_ids(plan.enabled_metric_ids)
    benchmark_caps = benchmark.initialize(plan.run_context)
    policy_caps = policy.initialize(plan.run_context)
    return preflight_components(plan, benchmark_caps, policy_caps, benchmark.list_tasks(), metric_registry)


def preflight_components(plan, benchmark_caps, policy_caps, task_catalog, metric_registry) -> ConnectionReport:
    """Check declared boundaries without initializing an adapter or simulator."""
    metric_order = metric_registry.ordered_ids(plan.enabled_metric_ids)
    try:
        policy_runtime_details(policy_caps.metadata)
    except ValueError as exc:
        raise ConnectionError(f"invalid policy evidence: {exc}") from exc
    compatibility = negotiate_capabilities(benchmark_caps, policy_caps)
    compatibility.require_compatible()
    tasks_by_id = {task.task_id: task for task in task_catalog}
    missing_tasks = [str(task_id) for task_id in plan.selected_task_ids if task_id not in tasks_by_id]
    if missing_tasks:
        raise ConnectionError(f"selected benchmark tasks do not exist: {', '.join(missing_tasks)}")
    selected = tuple(tasks_by_id[task_id] for task_id in plan.selected_task_ids)
    plugins = []
    for metric_id in plan.enabled_metric_ids:
        try:
            plugins.append(metric_registry.resolve(metric_id))
        except Exception as exc:
            raise ConnectionError(f"enabled metric is not registered: {metric_id}") from exc
    available, conditional = [], []
    signal_specs = {spec.name: spec for spec in benchmark_caps.signal_registry}
    recording = plan.trace_recording_policy
    for plugin in plugins:
        static_missing = []
        for requirement in plugin.requirements.signals:
            spec = signal_specs.get(requirement.name)
            if spec is None and requirement.required:
                static_missing.append(f"signal:{requirement.name}")
            elif spec is not None:
                try:
                    dtype_matches = np.dtype(spec.dtype) == np.dtype(requirement.expected_dtype)
                except (TypeError, ValueError):
                    dtype_matches = False
                if not dtype_matches or spec.shape != requirement.expected_shape:
                    static_missing.append(f"signal:{requirement.name}:shape_or_dtype")
                if spec.access not in requirement.allowed_access:
                    static_missing.append(f"signal:{requirement.name}:access")
                if spec.access.value == "privileged" and not recording.record_privileged_signals:
                    static_missing.append(f"recording-disabled:{requirement.name}")
                if spec.access.value == "evaluation_only" and not recording.record_evaluation_signals:
                    static_missing.append(f"recording-disabled:{requirement.name}")
        if static_missing:
            conditional.append(plugin.descriptor.metric_id)
        else:
            available.append(plugin.descriptor.metric_id)
    # Required aggregate outputs inherit unavailable dependencies. A task-level
    # method cannot become available merely because it declares no raw signals.
    for metric_id in metric_order:
        if any(item.metric_id in conditional for item in metric_registry.dependencies.get(metric_id, ())):
            if metric_id in available:
                available.remove(metric_id)
            if metric_id not in conditional:
                conditional.append(metric_id)
    blocked = sorted(set(plan.required_metric_ids) & set(conditional))
    if blocked and plan.unavailable_metric_policy is MetricAvailabilityPolicy.REQUIRE_SELECTED:
        raise ConnectionError(f"required metrics are statically unavailable: {', '.join(blocked)}")
    return ConnectionReport(
        benchmark_caps.component_name,
        benchmark_caps.component_version,
        policy_caps.component_name,
        policy_caps.component_version,
        benchmark_caps.contract_version,
        compatibility,
        selected,
        tuple(plugin.descriptor for plugin in plugins),
        plan.required_metric_ids,
        tuple(sorted(available)),
        tuple(sorted(conditional)),
        plan.hash,
        {
            "metric_runtime_samples_are_conditional": True,
            "metric_task_contexts": {str(task.task_id): {
                "suite_name": task.suite_name, "task_name": task.task_name,
                "task_index": task.task_index, "metadata": dict(task.metadata),
            } for task in selected},
            "benchmark_capabilities": dict(benchmark_caps.metadata),
            "policy_capabilities": dict(policy_caps.metadata),
        },
    )
