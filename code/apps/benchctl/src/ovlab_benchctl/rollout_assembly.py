"""Publish a verified set of TCP worker traces without initializing live adapters."""
from dataclasses import replace

from ovlab_execution_sdk import ExecutionCompatibilityError


def _check_handshake(identity, remote, policy_sha256, expected_backend):
    from ovlab_execution_sdk import Endpoint
    from ovlab_remote_policy.protocol import PROTOCOL_VERSION
    from ovlab_runner.canonical_readers import digest
    from .rollout_coordinator import stable_backend, stable_handshake

    handshake = stable_handshake(remote)
    transport = handshake.pop("transport")
    health = handshake.pop("health_at_initialize")
    endpoint = Endpoint(**{key: transport[key] for key in ("transport", "protocol", "host", "port")})
    if (endpoint.transport != "tcp" or endpoint.protocol != PROTOCOL_VERSION
            or handshake["protocol_version"] != PROTOCOL_VERSION or health["protocol_version"] != PROTOCOL_VERSION
            or type(health["pid"]) is not int or health["pid"] <= 0 or health["state"] != "ready"):
        raise ExecutionCompatibilityError("invalid remote policy evidence")
    required = {"model_identity", "normalization_identity", "prompt_template_identity", "action_codec_identity"}
    if required - handshake.keys():
        raise ExecutionCompatibilityError("incomplete stored policy handshake")
    versions = handshake["runtime_versions"]
    if (versions.get("execution_policy_sha256") != policy_sha256
            or versions.get("execution_service_persistent") != "true"):
        raise ExecutionCompatibilityError("stored policy differs from the selected checkpoint or service contract")
    if expected_backend and versions.get("deployment_execution_backend") != stable_backend(expected_backend):
        raise ExecutionCompatibilityError("stored policy backend differs from the selected execution artifact")
    if digest(handshake) != digest(identity):
        raise ExecutionCompatibilityError("stored policy handshake differs from its rollout identity")
    return handshake


def _connection_metadata(runtime, policy, contexts, policy_sha256, expected_backend, benchmark_identity):
    """Keep the original observations per unit and compare stable negotiation data."""
    from ovlab_runner.canonical_readers import digest, plain
    from ovlab_runner.connection import worker_policy_evidence

    fields = plain(runtime["connection_metadata"])
    benchmark_caps, policy_caps = fields["benchmark_capabilities"], fields["policy_capabilities"]
    if not isinstance(benchmark_caps, dict) or not isinstance(policy_caps, dict):
        raise ExecutionCompatibilityError("invalid stored worker capabilities")
    if (fields["metric_runtime_samples_are_conditional"] is not True
            or digest(fields["metric_task_contexts"]) != digest(contexts)):
        raise ExecutionCompatibilityError("stored metric context differs from worker tasks")
    remote = runtime["policy"]["remote_policy"]
    if digest(policy_caps["remote_policy"]) != digest(remote):
        raise ExecutionCompatibilityError("stored policy capabilities differ from the runtime handshake")
    evidence = worker_policy_evidence(runtime)
    # The complete observations stay in the sealed per-unit runtime inventory.
    policy_caps.pop("rollout_evidence", None)
    policy_caps.pop("rollout_observations", None)
    policy_caps["remote_policy"] = _check_handshake(policy, remote, policy_sha256, expected_backend)
    if benchmark_identity is not None:
        fields["benchmark_capabilities"] = benchmark_identity(benchmark_caps)
    return fields, evidence


def recorded_connection(declaration, plan, identity, runtimes, *, policy_sha256, expected_backend=None,
                        benchmark_identity=None):
    """Match the original worker handshake and tasks against a fresh static preflight."""
    from ovlab_core.policy_evidence import common_policy_evidence
    from ovlab_runner.canonical_readers import digest

    try:
        benchmark, policy = identity["benchmark"], identity["policy"]
        if (len(benchmark) != 3 or len(policy) != 3 or not isinstance(benchmark[2], dict)
                or benchmark[:2] != [declaration.benchmark_name, declaration.benchmark_version]
                or policy[:2] != [declaration.policy_name, declaration.policy_version]
                or not runtimes):
            raise ExecutionCompatibilityError("stored component identity differs from the declared providers")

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
        metadata = None
        observations = []
        for runtime in runtimes:
            fields, evidence = _connection_metadata(
                runtime, policy[2], contexts, policy_sha256, expected_backend, benchmark_identity,
            )
            observations.append(evidence)
            if metadata is not None and digest(fields) != digest(metadata):
                raise ExecutionCompatibilityError("stored worker connection metadata disagree")
            metadata = fields
        common = common_policy_evidence(observations)
        if common is not None:
            metadata["policy_capabilities"]["rollout_evidence"] = common
        metadata["connection_source"] = "verified_rollout_units"
        return replace(declaration, selected_tasks=tuple(tasks), plan_hash=plan.hash, metadata=metadata)
    except ExecutionCompatibilityError:
        raise
    except ValueError as exc:
        raise ExecutionCompatibilityError(f"invalid worker evidence for offline assembly: {exc}") from exc
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ExecutionCompatibilityError("invalid worker evidence for offline assembly") from exc


def assemble(prepared, store, launch, policy_sha256, expected_backend, *, repository_root):
    from functools import partial
    from ovlab_runner import ExperimentRunner, FilesystemRunArtifactStore
    from .benchmark_plugins import _runtime_identity, benchmark_for_document

    project = None
    if "benchmark_identity" in prepared.plan.metadata:
        document = prepared.resolved.scientific_config["components"]["benchmark"]
        owner = benchmark_for_document(document, repository_root)
        project = partial(_runtime_identity, owner)

    def connection(identity, runtimes):
        return recorded_connection(prepared.declaration, prepared.plan, identity, runtimes,
                                   policy_sha256=policy_sha256, expected_backend=expected_backend,
                                   benchmark_identity=project)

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
