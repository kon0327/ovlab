"""Publish a verified set of TCP worker traces without initializing live adapters."""
from dataclasses import replace

from ovlab_execution_sdk import ExecutionCompatibilityError


def _check_handshake(identity, runtime, policy_sha256, expected_backend):
    from ovlab_runner.canonical_readers import digest
    from .rollout_coordinator import stable_backend, stable_handshake

    handshake = stable_handshake(runtime["policy"]["remote_policy"])
    for key in ("transport", "health_at_initialize"):
        handshake.pop(key, None)
    versions = handshake["runtime_versions"]
    if (versions.get("execution_policy_sha256") != policy_sha256
            or versions.get("execution_service_persistent") != "true"):
        raise ExecutionCompatibilityError("stored policy differs from the selected checkpoint or service contract")
    if expected_backend and versions.get("deployment_execution_backend") != stable_backend(expected_backend):
        raise ExecutionCompatibilityError("stored policy backend differs from the selected execution artifact")
    if digest(handshake) != digest(identity):
        raise ExecutionCompatibilityError("stored policy handshake differs from its rollout identity")


def recorded_connection(declaration, plan, identity, runtimes, *, policy_sha256, expected_backend=None):
    """Match the original worker handshake and tasks against a fresh static preflight."""
    try:
        benchmark, policy = identity["benchmark"], identity["policy"]
        if (benchmark[:2] != [declaration.benchmark_name, declaration.benchmark_version]
                or policy[:2] != [declaration.policy_name, declaration.policy_version]
                or not runtimes):
            raise ExecutionCompatibilityError("stored component identity differs from the declared providers")
        for runtime in runtimes:
            _check_handshake(policy[2], runtime, policy_sha256, expected_backend)

        # Runtime descriptors may refine catalog metadata. Retain the exact
        # task contexts that the workers used for per-task metric aggregation.
        tasks = []
        contexts = {}
        for task, row in zip(declaration.selected_tasks, identity["tasks"], strict=True):
            if (str(task.task_id), task.suite_name, task.task_name, task.task_index,
                    task.natural_language_instruction, task.maximum_steps) != (
                    row["id"], row["suite"], row["name"], row["index"], row["instruction"], row["maximum_steps"]):
                raise ExecutionCompatibilityError("stored task identity differs from the benchmark catalog")
            tasks.append(replace(task, metadata=row["metadata"]))
            contexts[row["id"]] = dict(suite_name=task.suite_name, task_name=task.task_name,
                                       task_index=task.task_index, metadata=row["metadata"])
        metadata = dict(declaration.metadata)
        # Older stores have only the handshake and runtime, without the full
        # negotiation metadata. Use the declaration for their capability fields.
        fields = runtimes[0].get("connection_metadata", {})
        for key in ("policy_capabilities", "benchmark_capabilities"):
            if key in fields:
                metadata[key] = fields[key]
        metadata.update(metric_task_contexts=contexts, connection_source="verified_rollout_units")
        return replace(declaration, selected_tasks=tuple(tasks), plan_hash=plan.hash, metadata=metadata)
    except ExecutionCompatibilityError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ExecutionCompatibilityError("invalid worker evidence for offline assembly") from exc


def assemble(prepared, store, launch, policy_sha256, expected_backend):
    from ovlab_runner import ExperimentRunner, FilesystemRunArtifactStore

    def connection(identity, runtimes):
        return recorded_connection(prepared.declaration, prepared.plan, identity, runtimes,
                                   policy_sha256=policy_sha256, expected_backend=expected_backend)

    runner = ExperimentRunner(
        prepared.plan, None, None, FilesystemRunArtifactStore(prepared.root),
        metric_registry=prepared.metric_registry,
        configuration_snapshot=prepared.resolved.configuration_snapshot(),
        postprocessor=prepared.postprocessor,
        postprocessor_failure_policy=prepared.resolved.reporting_settings.failure_policy,
    )
    try:
        runner.run_from_units(store, block_size=launch.block_size, connection_from_evidence=connection)
    finally:
        runner.close()
