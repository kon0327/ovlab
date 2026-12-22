"""Thin application services used by the unified OVLAB command line."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid

from ovlab_core.contracts import OVLAB_VERSION
from ovlab_core.experiment_scope import ExperimentScope

from .source_checks import planning_sources
from .registry import with_registry

from .errors import ConfigCompatibilityError, ConfigReferenceError
from .models import MockPolicySettings, ResolvedExperimentConfig
from .resolver import ConfigResolver
from .strict_yaml import dumps, load
from .versioning import CLI_VERSION, repository_revision
from .run_references import (
    RunReferenceUnavailableError, resolve_run_reference_across,
    resolve_run_reference_tree,
)


CLI_SCHEMA_VERSION = "ovlab-cli/1.0.0"


@dataclass(frozen=True)
class _Evaluation:
    plan: object
    resolved: ResolvedExperimentConfig
    metric_registry: object
    root: Path
    postprocessor: object
    declaration: object


def _readable_run_id(
    experiment_name: str,
    created_wall_time_utc_ns: int,
    entropy: str,
    *,
    timezone=None,
) -> str:
    """Build a unique, host-local, human-readable run identifier."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", experiment_name).strip("._-")
    slug = slug[:180] or "experiment"
    seconds = created_wall_time_utc_ns // 1_000_000_000
    moment = datetime.fromtimestamp(seconds, tz=timezone)
    if timezone is None:
        moment = moment.astimezone()
    timestamp = moment.strftime("%Y-%m-%d_%H-%M-%S")
    digest = hashlib.sha256(
        f"{experiment_name}\0{created_wall_time_utc_ns}\0{entropy}".encode("utf-8")
    ).hexdigest()[:8]
    return f"{slug}_{timestamp}_{digest}"


def _plain(value):
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "items"):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _action_spec(spec) -> dict[str, object]:
    return {
        "dimension": spec.dimension,
        "representation": spec.representation.value,
        "translation_indices": list(spec.translation_indices),
        "rotation_indices": list(spec.rotation_indices),
        "gripper_indices": list(spec.gripper_indices),
        "rotation_representation": spec.rotation_representation.value,
        "gripper_convention": spec.gripper_convention.value,
        "units": list(spec.units),
        "minimum": None if spec.minimum is None else spec.minimum.tolist(),
        "maximum": None if spec.maximum is None else spec.maximum.tolist(),
        "dtype": spec.dtype,
        "control_frequency_hz": spec.control_frequency_hz,
    }


def _observation_requirements(requirements) -> dict[str, object]:
    return {
        "images": [
            {
                "name": item.name,
                "shapes": [list(shape) for shape in item.shapes],
                "dtype": item.dtype,
                "encodings": [value.value for value in item.encodings],
                "color_spaces": [value.value for value in item.color_spaces],
                "minimum_count": item.minimum_count,
                "maximum_count": item.maximum_count,
                "required": item.required,
            }
            for item in requirements.images
        ],
        "proprioception": [
            {
                "name": item.name,
                "shapes": [list(shape) for shape in item.shapes],
                "dtype": item.dtype,
                "units": list(item.units),
                "required": item.required,
            }
            for item in requirements.proprioception
        ],
        "minimum_image_count": requirements.minimum_image_count,
        "maximum_image_count": requirements.maximum_image_count,
        "minimum_proprioception_count": requirements.minimum_proprioception_count,
        "maximum_proprioception_count": requirements.maximum_proprioception_count,
    }


class OvlabApplication:
    """Orchestrate owner APIs; it contains no model, rollout, metric, or trace logic."""

    def __init__(self, repository_root: str | Path | None = None, *, environment=None) -> None:
        values = os.environ if environment is None else environment
        configured_root = values.get("OVLAB_ROOT")
        root = Path(repository_root or configured_root or Path(__file__).resolve().parents[5]).resolve()
        self.repository_root = root
        self.config_root = root / "configs"
        self.environment = values
        self._resolver = None

    @property
    def resolver(self) -> ConfigResolver:
        """Construct the experiment resolver only for configuration operations.

        Dataset and finalized-artifact inspection are valid in purpose-built
        images that intentionally contain no portable experiment tree.
        """
        if self._resolver is None:
            self._resolver = ConfigResolver(self.config_root, repository_root=self.repository_root, environment=self.environment)
        return self._resolver

    def _config_path(self, config: str | Path) -> Path:
        from .config_references import ConfigReferences
        references = ConfigReferences(self.repository_root, self.config_root)
        if str(config).startswith(("plugin:", "module:", "ovlab:")):
            path = references.source(str(config))
            if not path.is_file():
                raise ConfigReferenceError(f"configuration does not exist: {config}")
            return path
        path = Path(config).expanduser()
        if not path.is_absolute():
            direct = self.repository_root / path
            path = direct if direct.is_file() else references.source(str(path))
        path = path.resolve()
        if not path.is_file():
            raise ConfigReferenceError(f"configuration does not exist: {path}")
        references.origin(path)
        return path

    def _relative(self, path: Path) -> str:
        from .config_references import ConfigReferences
        return ConfigReferences(self.repository_root, self.config_root).reference(path)

    def _local_profile(self, override: str | Path | None = None) -> Path:
        configured = override if override is not None else self.environment.get("OVLAB_LOCAL_PROFILE")
        path = Path(configured).expanduser() if configured else self.config_root / "local/profile.yaml"
        if not path.is_absolute():
            path = self.repository_root / path
        if not path.is_file():
            raise ConfigReferenceError(
                "runtime resolution requires --profile, OVLAB_LOCAL_PROFILE, or configs/local/profile.yaml"
            )
        return path.resolve()

    def _data_roots(self, *, runs_root=None):
        data_root = self._data_root()
        runs = Path(
            runs_root or self.environment.get("OVLAB_RUNS_ROOT", data_root / "runs")
        ).expanduser().resolve()
        exports = Path(
            self.environment.get("OVLAB_EXPORTS_ROOT", runs.parent / "exports")
        ).expanduser().resolve()
        derived = exports / "evaluate" / "derived"
        return runs, derived, exports

    def _data_root(self) -> Path:
        return Path(
            self.environment.get("OVLAB_DATA_ROOT", self.repository_root.parent / "ovlab-data")
        ).expanduser().resolve()

    def _data_manager(self):
        from .data_management import DataManager
        runs, _, exports = self._data_roots()
        archive = self.environment.get("OVLAB_ARCHIVE_ROOT")
        return DataManager(
            self._data_root(), runs,
            exports_root=exports,
            archive_root=None if archive is None else Path(archive),
        )

    def _benchmark_run(self, reference):
        runs, _, _ = self._data_roots()
        try:
            return resolve_run_reference_tree(
                runs, str(reference), category="evaluate", label="evaluation run",
            )
        except RunReferenceUnavailableError:
            return resolve_run_reference_across(
                (runs / "evaluate", runs), str(reference), label="evaluation run",
            )

    def _benchmark_run_id(self, reference) -> str:
        return self._benchmark_run(reference).run_id

    def _benchmark_run_path(self, reference) -> Path:
        candidate = Path(reference).expanduser()
        if candidate.is_absolute() or len(candidate.parts) != 1 or candidate.exists():
            return candidate.resolve()
        return self._benchmark_run(str(reference)).path

    def _training_run_id(self, reference) -> str:
        return self._training_run(reference).run_id

    def _training_run(self, reference):
        runs, _, _ = self._data_roots()
        legacy = self._model_data_root() / "training-runs"
        try:
            return resolve_run_reference_tree(
                runs, str(reference), category="train", label="training run",
            )
        except RunReferenceUnavailableError:
            candidate = Path(reference).expanduser()
            if candidate.is_absolute() and candidate.parent.resolve() == legacy.resolve():
                return resolve_run_reference_across((legacy,), candidate.name, label="training run")
            return resolve_run_reference_across(
                (runs / "train", legacy), str(reference), label="training run",
            )

    def _model_data_root(self) -> Path:
        """Host-visible model data; never part of a scientific identity."""
        return Path(
            self.environment.get(
                "OVLAB_MODEL_DATA_ROOT",
                self.environment.get("OVLAB_DATA_ROOT", self.repository_root.parent / "ovlab-data"),
            )
        ).expanduser().resolve()

    def _training_profile(self, reference):
        from .training_composition import load_training_profile
        from .config_paths import resolve_config_path

        path = resolve_config_path(reference, self.repository_root, "experiments/training")
        if not path.is_file():
            raise ConfigReferenceError(f"training profile does not exist: {path.resolve()}")
        return path.resolve(), load_training_profile(path, config_root=(self.repository_root / "experiments" if path.is_relative_to(self.repository_root / "experiments") else self.config_root))

    @with_registry
    @planning_sources()
    def resolve(
        self, config: str | Path, *, mode: str = "descriptor",
        local_profile: str | Path | None = None,
    ):
        if mode not in {"descriptor", "runtime"}:
            raise ValueError("mode must be descriptor or runtime")
        path = self._config_path(config)
        header = load(path)
        from .policy_plugins import plugin_for_document, call_plugin
        plugin = plugin_for_document(header.get("kind"), self.repository_root)
        if plugin:
            document = self.resolver.load_component(self._relative(path), header["kind"])
            return {**call_plugin(plugin, "resolve_document", document, runtime=mode == "runtime"), "source": self._relative(path)}
        if header.get("kind") != "experiment":
            kind = header.get("kind")
            document = self.resolver.load_component(self._relative(path), kind)
            return document
        execution = self.environment.get("OVLAB_EXECUTION_PROFILE")
        return self.resolver.resolve(
            path,
            local_profile=self._local_profile(local_profile),
            execution_profile=execution,
            environment=self.environment,
        )

    def validate(self, config: str | Path, *, mode: str) -> dict[str, object]:
        resolved = self.resolve(config, mode=mode)
        if isinstance(resolved, ResolvedExperimentConfig):
            if mode == "runtime" and resolved.benchmark_context is not None:
                self.preflight(resolved)
            return {
                "valid": True,
                "mode": mode,
                "kind": "experiment",
                "experiment_id": resolved.experiment_id,
                "scientific_config_hash": resolved.scientific_config_hash,
                "execution_config_hash": resolved.execution_config_hash,
            }
        return {
            "valid": True,
            "mode": mode,
            "kind": resolved.get("kind"),
            "scientific_config_hash": resolved.get("scientific_config_hash"),
            "execution_config_hash": resolved.get("execution_config_hash"),
        }

    def preflight(self, resolved: ResolvedExperimentConfig, *, template_capabilities=None):
        """Negotiate declared model/benchmark/tasks/metrics without runtime startup."""
        from ovlab_core.contracts import RunContext, RunId
        from .metric_runtime import declaration_registry
        from ovlab_runner import preflight_components
        from .benchmark_plugins import benchmark_for_document, call_benchmark
        from .policy_plugins import plugin_for_type, call_plugin
        components = resolved.scientific_config["components"]
        benchmark = benchmark_for_document(components["benchmark"], self.repository_root)
        policy = plugin_for_type(components["policy"]["type"], self.repository_root,
                                 provider=components["policy"].get("provider"))
        capabilities = template_capabilities or call_plugin(policy, "describe_capabilities", resolved.policy_settings)
        catalog = call_benchmark(benchmark, "task_catalog", resolved.benchmark_settings)
        selected = resolved.benchmark_context.task_set.task_ids
        context = RunContext(RunId("contract-preflight"), 0, resolved.experiment_id,
                             resolved.protocol_settings.base_seed)
        plan = resolved.create_plan(context, selected)
        return preflight_components(plan, resolved.benchmark_context.capabilities,
                                    capabilities, catalog.tasks, declaration_registry(resolved.metric_settings))

    def resolved_document(self, config: str | Path, *, mode: str):
        value = self.resolve(config, mode=mode)
        return _plain(value.document() if isinstance(value, ResolvedExperimentConfig) else value)

    def default_socket(self, config: str | Path) -> Path:
        configured = self.environment.get("OVLAB_POLICY_SOCKET")
        if configured:
            return Path(configured)
        path = self._config_path(config)
        raw = load(path)
        identity = raw.get("id") or raw.get("experiment", {}).get("id") or path.stem
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", identity).strip(".-") or "policy"
        return Path("/tmp") / f"ovlab-{os.getuid()}" / f"{slug}.sock"

    def _resolved_experiment(
        self, config: str | Path, *, local_profile: str | Path | None = None,
    ) -> ResolvedExperimentConfig:
        resolved = self.resolve(config, mode="runtime", local_profile=local_profile)
        if not isinstance(resolved, ResolvedExperimentConfig):
            raise ConfigCompatibilityError("operation requires a complete experiment configuration")
        return resolved

    @staticmethod
    def _identity_provider(capabilities):
        if capabilities.component_name not in {"mock-policy", "handshake-only-policy", "qualification-test-policy"}:
            raise ConfigCompatibilityError(
                f"no registered service identity provider for {capabilities.component_name!r}"
            )
        metadata = capabilities.metadata
        checkpoint = dict(metadata.get("checkpoint_identity", metadata.get("runtime", {}).get("verified_artifact", {})))
        method = metadata.get("method_descriptor")
        return OvlabApplication._with_deployment_identity({
            "model_identity": checkpoint or {"availability": "unavailable"},
            "normalization_identity": {
                "unnorm_key": checkpoint.get("unnorm_key", "unavailable"),
                "action_statistics_identity": checkpoint.get("action_statistics_identity", "unavailable"),
            },
            "prompt_template_identity": metadata.get("prompt_template", "unavailable"),
            "action_codec_identity": {
                "identifier": metadata.get("action_codec", "unavailable"),
                "conversion_owner": metadata.get("action_codec_owner", "unavailable"),
                "application_count": 1,
                "output_gripper_convention": capabilities.output_action_spec.gripper_convention.value,
            },
            "runtime_versions": {
                "policy_component": f"{capabilities.component_name}@{capabilities.component_version}",
                "protocol_component": f"ovlab-remote-policy@{OVLAB_VERSION}",
            },
            **({"method_descriptor": _plain(method)} if method is not None else {}),
        })

    @staticmethod
    def _deployment_provenance(environment=None) -> dict[str, str]:
        values = os.environ if environment is None else environment
        mapping = {
            "image_role": "OVLAB_IMAGE_ROLE",
            "image_reference": "OVLAB_IMAGE_REFERENCE",
            "image_digest": "OVLAB_IMAGE_DIGEST",
            "source_manifest_sha256": "OVLAB_SOURCE_MANIFEST_SHA256",
            "source_dirty": "OVLAB_SOURCE_DIRTY",
            "dependency_lock_sha256": "OVLAB_LOCK_SHA256",
            "dockerfile_sha256": "OVLAB_DOCKERFILE_SHA256",
            "build_target": "OVLAB_BUILD_TARGET",
            "python_version": "OVLAB_PYTHON_VERSION",
            "cuda_runtime_version": "OVLAB_CUDA_RUNTIME_VERSION",
            "deployment_manifest_sha256": "OVLAB_DEPLOYMENT_MANIFEST_SHA256",
            "config_bundle_sha256": "OVLAB_CONFIG_BUNDLE_SHA256",
            "container_runtime_version": "OVLAB_CONTAINER_RUNTIME_VERSION",
            "service_topology": "OVLAB_SERVICE_TOPOLOGY",
            "execution_backend": "OVLAB_EXECUTION_BACKEND",
            "offline_mode": "OVLAB_OFFLINE_MODE",
            "mount_contract": "OVLAB_MOUNT_CONTRACT",
            "checkpoint_id": "OVLAB_CHECKPOINT_ID",
            "checkpoint_source_kind": "OVLAB_CHECKPOINT_SOURCE_KIND",
            "checkpoint_host_path": "OVLAB_CHECKPOINT_HOST_PATH",
            "checkpoint_repository": "OVLAB_CHECKPOINT_REPOSITORY",
            "checkpoint_revision": "OVLAB_CHECKPOINT_REVISION",
            "checkpoint_sha256": "OVLAB_CHECKPOINT_SHA256",
        }
        return {
            key: values[name]
            for key, name in mapping.items()
            if isinstance(values.get(name), str) and values[name]
        }

    @staticmethod
    def _with_deployment_identity(identity):
        result = dict(identity)
        runtime = dict(result["runtime_versions"])
        for key, value in OvlabApplication._deployment_provenance().items():
            runtime[f"deployment_{key}"] = value
        result["runtime_versions"] = runtime
        return result

    @with_registry
    def serve(self, config: str | Path, *, socket_path: str | Path | None = None, adapter_factory=None,
              host: str = "127.0.0.1", port: int | None = None, persistent: bool = False) -> dict[str, object]:
        path = self._config_path(config)
        from .policy_plugins import plugin_for_document
        if plugin_for_document(load(path).get("kind"), self.repository_root):
            self.resolve(path, mode="runtime")
            raise ConfigCompatibilityError("descriptor must resolve to a runnable policy configuration")
        if load(path).get("kind") == "deployment":
            from .model_deployment import resolve_policy_service
            resolved = resolve_policy_service(self, path)
        else:
            resolved = self._resolved_experiment(path)
        from .policy_plugins import plugin_for_type, call_plugin
        policy_type = getattr(resolved, "policy_type", None)
        if policy_type is None and hasattr(resolved, "scientific_config"):
            policy_type = resolved.scientific_config["components"]["policy"]["type"]
        policy_document = resolved.scientific_config["components"]["policy"] if hasattr(resolved, "scientific_config") else getattr(resolved, "policy_document", {})
        plugin = plugin_for_type(policy_type, self.repository_root, provider=policy_document.get("provider")) if policy_type and policy_type != "mock" else None
        if plugin is None and adapter_factory is None:
            raise ConfigCompatibilityError("policy serving requires an explicitly selected plugin; mock adapters are test-only")
        adapter = (adapter_factory(resolved.policy_settings) if adapter_factory else
                   call_plugin(plugin, "create_adapter", resolved.policy_settings))
        socket = Path(socket_path) if socket_path is not None else self.default_socket(path)
        if port is None:
            socket.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(socket.parent, 0o700)
        from ovlab_core.contracts import RunContext, RunId
        from ovlab_remote_policy.service import PolicyService
        startup_context = RunContext(
            RunId(f"service-{uuid.uuid4().hex}"),
            time.time_ns(),
            resolved.experiment_id,
            resolved.protocol_settings.base_seed,
        )
        policy_identity = None
        if plugin is not None and port is not None:
            from .policy_execution_identity import policy_execution_identity
            policy_identity = policy_execution_identity(self.repository_root, path, self.environment, config_root=self.config_root)

        def identity_provider(caps):
            identity = (self._with_deployment_identity(call_plugin(plugin, "identity", caps))
                        if plugin else self._identity_provider(caps))
            if policy_identity is not None:
                identity["runtime_versions"]["execution_policy_sha256"] = policy_identity
                identity["runtime_versions"]["execution_service_persistent"] = str(persistent).lower()
            return identity

        service = PolicyService(
            socket,
            adapter,
            identity_provider=identity_provider,
            startup_context=startup_context,
            listen_address=(host, port) if port is not None else None,
            persistent=persistent,
        )
        import signal
        import threading
        handle_shutdown = port is not None and threading.current_thread() is threading.main_thread()
        previous = signal.getsignal(signal.SIGTERM) if handle_shutdown else None
        if handle_shutdown:
            signal.signal(signal.SIGTERM, lambda _signal, _frame: service.shutdown())
        try:
            service.serve()
        finally:
            if handle_shutdown:
                signal.signal(signal.SIGTERM, previous)
        return {"socket": str(socket) if port is None else None, "host": host if port else None,
                "port": port, "closed": True}

    @staticmethod
    def service_health(socket_path: str | Path | None = None, *, host="127.0.0.1", port=None) -> dict[str, object]:
        from ovlab_remote_policy import TcpPolicyClient, UnixPolicyClient
        from ovlab_remote_policy.errors import RemotePolicyServiceError

        client = (TcpPolicyClient(host, port, request_timeout_s=5.0) if port is not None
                  else UnixPolicyClient(socket_path, request_timeout_s=5.0))
        try:
            client.connect()
            result = client.health()
        finally:
            client.close_socket()
        # A persistent TCP worker answers Docker probes even while its owner
        # is running an episode. It is alive but cannot accept another run.
        ready = result["state"] == "ready"
        if not ready and not (port is not None and result["state"] == "episode_active"):
            raise RemotePolicyServiceError(
                f"policy service is not ready (state={result['state']!r})"
            )
        return {**result, "ready": ready, "prediction_count": 0, "trace_created": False}

    def connect(self, config: str | Path, *, socket_path: str | Path | None = None,
                host: str = "127.0.0.1", port: int | None = None) -> dict[str, object]:
        from ovlab_core import negotiate_capabilities
        from ovlab_core.contracts import RunContext, RunId
        from ovlab_remote_policy import RemotePolicyAdapter, TcpPolicyClient, UnixPolicyClient

        resolved = self._resolved_experiment(config)
        if resolved.benchmark_context is not None:
            benchmark_capabilities = resolved.benchmark_context.capabilities
        else:
            describe = getattr(resolved.benchmark_settings, "describe_capabilities", None)
            if not callable(describe):
                raise ConfigCompatibilityError("benchmark must declare its configured capabilities")
            benchmark_capabilities = describe(resolved.action_spec)
        if socket_path is not None and port is not None:
            raise ConfigCompatibilityError("connect requires either a Unix socket or TCP endpoint")
        if port is not None:
            client = TcpPolicyClient(host, port)
        else:
            socket = Path(socket_path) if socket_path is not None else self.default_socket(config)
            client = UnixPolicyClient(socket)
        policy = RemotePolicyAdapter(client)
        context = RunContext(RunId(f"connect-{uuid.uuid4().hex}"), time.time_ns(), resolved.experiment_id, 0)
        try:
            policy_capabilities = policy.initialize(context)
            report = negotiate_capabilities(benchmark_capabilities, policy_capabilities)
            handshake = policy.handshake
            return {
                "policy": handshake.get("model_identity"),
                "protocol_version": handshake["protocol_version"],
                "observation_requirements": _observation_requirements(policy_capabilities.observation_requirements),
                "supports_single_action": policy_capabilities.supports_single_action,
                "supports_action_chunks": policy_capabilities.supports_action_chunks,
                "minimum_action_horizon": policy_capabilities.minimum_action_horizon,
                "maximum_action_horizon": policy_capabilities.maximum_action_horizon,
                "action_spec": _action_spec(policy_capabilities.output_action_spec),
                "normalization_identity": handshake["normalization_identity"],
                "compatible": report.compatible,
                "compatibility_issues": [
                    {"code": item.code, "severity": item.severity.value, "path": item.path, "message": item.message}
                    for item in report.issues
                ],
                "scientific_config_hash": resolved.scientific_config_hash,
                "execution_config_hash": resolved.execution_config_hash,
                "prediction_count": 0,
                "trace_created": False,
            }
        finally:
            policy.close()

    def execution_plan(
        self, config: str | Path, *, output_root: str | Path | None = None,
        local_profile: str | Path | None = None,
    ) -> dict[str, object]:
        resolved = self._resolved_experiment(config, local_profile=local_profile)
        output_path = resolved.artifact_settings.root if output_root is None else str(Path(output_root).expanduser().resolve())
        scope = ExperimentScope.from_environment(self.environment)
        if scope is not None and output_root is None:
            output_path = str(scope.runs_root(self._data_roots()[0], "evaluate"))
        elif output_root is None and Path(output_path).name == "runs":
            output_path = str(Path(output_path) / "evaluate")
        scientific = resolved.scientific_config
        return {
            "experiment_id": resolved.experiment_id,
            "policy": scientific["components"]["policy"]["type"],
            "benchmark": scientific["components"]["benchmark"]["type"],
            "metrics": list(resolved.metric_settings.enabled_metric_ids),
            "scientific_config_hash": resolved.scientific_config_hash,
            "execution_config_hash": resolved.execution_config_hash,
            "service_mode": "external-af-unix",
            "socket": str(self.default_socket(config)),
            "output_root": output_path,
            "side_effects_performed": False,
        }

    @staticmethod
    def _selected_tasks(resolved: ResolvedExperimentConfig):
        if resolved.benchmark_context is None:
            raise ConfigCompatibilityError("native execution requires a registered benchmark provider")
        return resolved.benchmark_context.task_set.task_ids

    def _prepare_evaluation(self, config, *, output_root=None, local_profile=None):
        from ovlab_core.contracts import RunContext, RunId

        resolved = self._resolved_experiment(config, local_profile=local_profile)
        declaration = self.preflight(resolved)
        scope = ExperimentScope.from_environment(self.environment)
        created_wall_time_utc_ns = time.time_ns()
        run_id = RunId(_readable_run_id(
            resolved.experiment_id,
            created_wall_time_utc_ns,
            uuid.uuid4().hex,
        ))
        context = RunContext(
            run_id,
            created_wall_time_utc_ns,
            resolved.experiment_id,
            resolved.protocol_settings.base_seed,
        )
        plan = resolved.create_plan(context, self._selected_tasks(resolved))
        from .metric_runtime import runtime_registry
        execution = None
        if self.environment.get("OVLAB_METRIC_EXECUTION"):
            try:
                execution = json.loads(self.environment["OVLAB_METRIC_EXECUTION"])
            except (ValueError, TypeError) as exc:
                raise ConfigCompatibilityError("invalid metric execution environment") from exc
            from .module_execution import validate_metric_execution
            execution = validate_metric_execution(execution)
            if execution["module_hash"] != resolved.metric_settings.module_hash:
                raise ConfigCompatibilityError("metric execution differs from the resolved scientific selection")
        metric_registry, configurations = runtime_registry(resolved.metric_settings,
            self.repository_root, environment=self.environment, execution=execution)
        plan = replace(plan, metric_configurations=configurations, metadata={
            **dict(plan.metadata), **({"metric_execution": execution} if execution is not None else {}),
        })
        plan = replace(plan, metadata={
            **dict(plan.metadata),
            **({"qualification": "test-provider"} if isinstance(resolved.policy_settings, MockPolicySettings) else {}),
            **({"experiment_scope": {"experiment_id": scope.experiment_id, "node": scope.node_path}} if scope is not None else {}),
            "cli": {
                "schema_version": CLI_SCHEMA_VERSION,
                "version": CLI_VERSION,
                "repository_revision": repository_revision(self.repository_root) or "unavailable",
                "command": "run",
                "resolved_config_identity": resolved.experiment_id,
                "scientific_config_hash": resolved.scientific_config_hash,
                "execution_config_hash": resolved.execution_config_hash,
                "service_topology": "external-tcp" if (self.environment.get("OVLAB_ROLLOUT_WORKERS")
                    or self.environment.get("OVLAB_POLICY_ENDPOINT")
                    or self.environment.get("OVLAB_ROLLOUT_ENDPOINTS")) else "external-af-unix",
                "socket": "machine-local",
                "output_root_overridden": output_root is not None,
            },
            "deployment": self._deployment_provenance(self.environment),
        })
        root = Path(resolved.artifact_settings.root) if output_root is None else Path(output_root).expanduser().resolve()
        if scope is not None and output_root is None:
            root = scope.runs_root(self._data_roots()[0], "evaluate")
        reporting = resolved.reporting_settings
        postprocessor = None
        postprocessing_mode = self.environment.get("OVLAB_POSTPROCESSING_MODE", "external")
        if postprocessing_mode not in {"external", "internal"}:
            raise ConfigCompatibilityError(
                "OVLAB_POSTPROCESSING_MODE must be 'external' or 'internal'"
            )
        if scope is None and output_root is None and root.name == "runs":
            root = root / "evaluate"
        if postprocessing_mode == "internal":
            from .report_services import SelectedRunReporter
            postprocessor = SelectedRunReporter(self, reporting, root)
        return _Evaluation(plan, resolved, metric_registry, root, postprocessor, declaration)

    def _evaluation_runner(self, prepared, config, *, endpoint=None):
        from ovlab_remote_policy import RemotePolicyAdapter, UnixPolicyClient
        from ovlab_runner import ExperimentRunner, FilesystemRunArtifactStore

        resolved = prepared.resolved
        environment = self.environment
        if endpoint is not None:
            environment = {**environment, "OVLAB_POLICY_ENDPOINT": json.dumps(endpoint.document())}
        if environment.get("OVLAB_POLICY_ENDPOINT"):
            from .execution_backend import remote_policy_adapter
            policy = remote_policy_adapter(self.repository_root, config, environment, config_root=self.config_root)
        else:
            policy = RemotePolicyAdapter(UnixPolicyClient(self.default_socket(config)))
        from .benchmark_plugins import benchmark_for_document, create_adapter
        benchmark_owner = benchmark_for_document(resolved.scientific_config["components"]["benchmark"], self.repository_root)
        return ExperimentRunner(
            prepared.plan,
            create_adapter(benchmark_owner, resolved.benchmark_settings),
            policy,
            FilesystemRunArtifactStore(prepared.root),
            metric_registry=prepared.metric_registry,
            configuration_snapshot=resolved.configuration_snapshot(),
            postprocessor=prepared.postprocessor,
            postprocessor_failure_policy=resolved.reporting_settings.failure_policy,
        )

    @with_registry
    def run(
        self, config: str | Path, *, output_root: str | Path | None = None,
        local_profile: str | Path | None = None,
    ) -> dict[str, object]:
        from ovlab_runner import FilesystemRunArtifactStore
        from .rollout_coordinator import RolloutLaunch, coordinate

        launch = RolloutLaunch.parse(self.environment)
        if launch:
            prepared = coordinate(self, launch, config, output_root, local_profile)
            compatible = True  # successful assembly requires a compatible connection
        else:
            prepared = self._prepare_evaluation(config, output_root=output_root, local_profile=local_profile)
            runner = self._evaluation_runner(prepared, config)
            try:
                report = runner.connect()
                runner.run()
                compatible = report.compatibility_report.compatible
            finally:
                runner.close()
        run_id = prepared.plan.run_context.run_id
        run_path = FilesystemRunArtifactStore(prepared.root)._run_path(run_id)
        return {
            "run_id": str(run_id),
            "run_path": str(run_path),
            "compatible": compatible,
            "scientific_config_hash": prepared.resolved.scientific_config_hash,
            "execution_config_hash": prepared.resolved.execution_config_hash,
            "status": "completed",
        }

    def inspect(self, path):
        from ovlab_runner import inspect_run
        return inspect_run(self._benchmark_run_path(path))

    def verify(self, path):
        from ovlab_runner import verify_run
        return verify_run(self._benchmark_run_path(path))

    def recompute_metrics(self, path):
        from ovlab_runner import recompute_run_metrics
        from .metric_runtime import recorded_selection, runtime_registry
        from ovlab_runner import verify_run
        run_path = self._benchmark_run_path(path)
        verify_run(run_path)
        plan = json.loads((run_path / "plan.json").read_text())
        selection = recorded_selection(plan, self.repository_root, environment=self.environment)
        registry, configurations = runtime_registry(selection, self.repository_root,
            environment=self.environment, purpose="recompute",
            execution=plan["metadata"].get("metric_execution"))
        return recompute_run_metrics(run_path, registry=registry, configurations=configurations)

    def report_generate(self, run, config=None, *, task_id=None, output=None):
        from .report_services import ReportService
        if output is not None:
            raise ConfigCompatibilityError("report output is selected by its module and immutable publication namespace")
        return ReportService(self).publish_run(run, config=config,
            context={"selection": {"task_id": task_id}} if task_id is not None else None)

    def report_publish(self, run, config=None, *, report_enabled=True, task_id=None, output=None):
        from .report_services import ReportService
        report = self.report_generate(run, config, task_id=task_id, output=output) if report_enabled else None
        isolated = ReportService(self).publish_run(run, kind="isolated", config=config)
        return {"schema_version": "ovlab.postprocessing-result/v1", "run_id": isolated["name"],
                "canonical_run_modified": False, "report": report, "isolated_export": isolated,
                "status": "completed"}

    def report_verify(self, run, config=None, *, build_id=None):
        from .report_services import ReportService
        selected = self._benchmark_run(run)
        return ReportService(self).verify(category="evaluate", kind="html", name=selected.run_id,
            build_id=build_id, run_path=selected.path)

    def report_profiles(self):
        from .extensions import ExtensionCatalog
        from .module_catalog import load_module
        from .registry import registry_path
        catalog = ExtensionCatalog(self.repository_root, registry_path=registry_path(self.repository_root))
        profiles = []
        references = [reference for project in catalog.list_projects(category="module")
                      for reference in project["providers"] if reference.startswith("module:report:")]
        for reference in references:
            definition = load_module(catalog, reference, expected_kind="report").describe()
            for profile in definition.profiles:
                profiles.append({"id": profile.profile_id, "provider": str(reference),
                                 "description": profile.description})
        return {"schema_version": "ovlab.report-profiles/v1", "profiles": profiles}

    def export_isolated(self, run_id, *, episode_id=None, config=None, category="evaluate"):
        from .report_services import ReportService
        return ReportService(self).publish_run(run_id, category=category, kind="isolated", config=config,
            context={"selection": {"episode_id": episode_id}} if episode_id is not None else None)

    def export_grouped(self, group_name, *, run_ids=(), config=None, category="evaluate", **selectors):
        from ovlab_runner.canonical_readers import open_evaluation_run, open_training_run
        from .report_services import ReportService
        all_runs, same_model_as, suite = (selectors.get(key) for key in ("all_runs", "same_model_as", "suite"))
        if category == "train" and (all_runs or same_model_as or suite):
            raise ConfigCompatibilityError("training grouped exports require explicit --runs")
        if all_runs or same_model_as:
            if run_ids:
                raise ConfigCompatibilityError("choose --runs or one automatic run selector")
            from ovlab_runner.canonical_readers import read_json
            runs, _, _ = self._data_roots()
            expected = None
            if same_model_as:
                reference = self._benchmark_run(same_model_as)
                expected = read_json(reference.path / "plan.json").get("metadata", {}).get("policy_configuration")
                if expected is None:
                    raise ConfigCompatibilityError("reference run has no recorded policy configuration for --same-model-as")
            candidates = []
            for manifest in sorted(runs.rglob("manifest.completed.json")):
                candidate = self._benchmark_run(manifest.parent)
                metadata = read_json(candidate.path / "plan.json").get("metadata", {})
                if expected is not None and metadata.get("policy_configuration") != expected:
                    continue
                if suite and suite not in metadata.get("benchmark_task_set", {}).get("suite_ids", []):
                    continue
                candidates.append(str(candidate.path))
            run_ids = tuple(candidates)
        elif suite:
            from ovlab_runner.canonical_readers import read_json
            run_ids = tuple(value for value in run_ids if suite in read_json(
                self._benchmark_run(value).path / "plan.json").get("metadata", {}).get("benchmark_task_set", {}).get("suite_ids", []))
        if len(run_ids) < 2:
            raise ConfigCompatibilityError("grouped exports require at least two canonical runs")
        selected = [(self._training_run(value) if category == "train" else self._benchmark_run(value))
                    for value in run_ids]
        runs, _, _ = self._data_roots()
        locations = [ExperimentScope.from_run_path(runs, item.path, category) if item.path.is_relative_to(runs)
                     else None for item in selected]
        scope = ExperimentScope.from_environment(self.environment)
        if scope is None and all(item is not None for item in locations):
            if len({item.experiment_id for item in locations}) != 1:
                raise ConfigCompatibilityError("grouped comparison requires runs from one experiment")
            common = list(locations[0].node_parts)
            for item in locations[1:]:
                while common and tuple(common) != item.node_parts[:len(common)]:
                    common.pop()
            scope = ExperimentScope(locations[0].experiment_id, tuple(common))
        elif any(item is not None for item in locations) and any(item is None for item in locations):
            raise ConfigCompatibilityError("grouped comparison cannot mix legacy and scoped runs")
        reader = open_training_run if category == "train" else open_evaluation_run
        return ReportService(self).publish_views(tuple(reader(item.path) for item in selected),
            kind="grouped", name=group_name, category=category, config=config, scope=scope,
            context={"comparison": {"name": group_name, "scope": "experiment" if scope is not None else "standalone"}})

    def export_verify(self, kind, name, *, category="evaluate", build_id=None):
        from .report_services import ReportService
        selected = ((self._training_run(name) if category == "train" else self._benchmark_run(name))
                    if kind == "isolated" else None)
        return ReportService(self).verify(category=category, kind=kind,
            name=selected.run_id if selected is not None else name, build_id=build_id,
            run_path=selected.path if selected is not None else None)

    def data_list(self, *, kind="all", archived=False, detail=False):
        return self._data_manager().list(kind=kind, archived=archived, detail=detail)

    def data_preview(self, action, *, force=False, **selector):
        if action not in {"archive", "delete"}:
            raise ValueError("data action must be archive or delete")
        return self._data_manager().preview(action, force=force, **selector)

    def data_archive(self, *, force=False, **selector):
        return self._data_manager().archive(force=force, **selector)

    def data_delete(self, *, force=False, **selector):
        return self._data_manager().delete(force=force, **selector)

    # Gate I dataset, training, and checkpoint application services. These
    # compose domain owners but never import model runtimes during read-only work.
    @staticmethod
    def dataset_providers():
        from .datasets import DatasetBridgeRegistry
        return {"schema_version": "ovlab.dataset-providers/v1", "providers": DatasetBridgeRegistry().providers()}

    def dataset_resolve(self, *, source, name, version="1", url=None, sha256=None, archive="auto", preparation=None, local_path=None, allow_local_http=False):
        from .datasets import DatasetRequest, DatasetStore
        request = DatasetRequest(
            source=source, name=name, version=version, url=url, sha256=sha256,
            archive=archive, preparation=preparation,
            local_path=None if local_path is None else Path(local_path),
            allow_local_http=allow_local_http,
        )
        return DatasetStore(self._model_data_root()).resolve(request).as_dict()

    def dataset_fetch(self, *, source, name, version="1", url=None, sha256=None, archive="auto", preparation=None, allow_dataset_download=False, allow_local_http=False):
        from .datasets import DatasetRequest, DatasetStore
        request = DatasetRequest(
            source=source, name=name, version=version, url=url, sha256=sha256,
            archive=archive, preparation=preparation, allow_local_http=allow_local_http,
        )
        return DatasetStore(self._model_data_root()).fetch(
            request, allow_download=allow_dataset_download,
            progress=lambda message: print(f"ovlab: dataset: {message}", file=__import__("sys").stderr),
        )

    def dataset_import(self, *, name, version, path, preparation=None):
        from .datasets import DatasetRequest, DatasetStore
        return DatasetStore(self._model_data_root()).import_local(DatasetRequest(
            source="local", name=name, version=version, local_path=Path(path), preparation=preparation,
        ))

    def dataset_prepare(self, dataset_id, preparation_format):
        from .datasets import DatasetStore
        return DatasetStore(self._model_data_root()).prepare(dataset_id, preparation_format)

    def dataset_list(self):
        from .datasets import DatasetStore
        return {"schema_version": "ovlab.dataset-list/v1", "datasets": DatasetStore(self._model_data_root()).list()}

    def dataset_inspect(self, dataset_id):
        from .datasets import DatasetStore
        return DatasetStore(self._model_data_root()).inspect(dataset_id)

    def dataset_verify(self, dataset_id):
        from .datasets import DatasetStore
        return DatasetStore(self._model_data_root()).verify(dataset_id)

    @with_registry
    def train_profiles(self):
        from .training_composition import load_training_document
        from .policy_plugins import plugin_config_roots, registry_document
        registry = registry_document(self.repository_root)
        candidates = []
        suffixes = {".yaml", ".yml", ".json"}
        for project, root in sorted(plugin_config_roots(self.repository_root).items()):
            templates = registry["projects"][project].get("config_templates", {}).get("train", [])
            paths = {root / reference for reference in templates}
            paths.update((root / "train").rglob("*"))
            for path in sorted(paths):
                if path.is_file() and path.suffix in suffixes:
                    relative = path.relative_to(root).as_posix()
                    candidates.append((path, f"plugin://{project}/{relative}", relative in templates))
        for root in (self.repository_root / "experiments/training", self.config_root / "train"):
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.suffix in suffixes and ".generated" not in path.parts:
                    candidates.append((path, path.relative_to(self.repository_root).as_posix(), False))
        profiles = []
        for path, reference, template in candidates:
            item = {"path": str(path), "reference": reference, "template": template}
            template_validated = False
            try:
                document = load_training_document(path, repository_root=self.repository_root, expected_kind="training")
                item["id"] = document.get("id", path.stem)
                if document.get("schema_version") != "ovlab.training-profile/v1" or not isinstance(document.get("trainer"), dict):
                    raise ValueError("training profile requires schema_version ovlab.training-profile/v1 and trainer")
                if template:
                    from .training_plugins import backend_for_profile
                    backend_for_profile(document).validate_profile_template(document)
                    template_validated = True
                from .training_profiles import TrainingProfile
                profile = TrainingProfile.from_document(document)
            except Exception as exc:
                # A declared template is composable source, not an executable
                # profile. Report validation diagnostics without marking an
                # intentionally incomplete document as an executable success.
                if template_validated:
                    item.update(valid=None, complete=False, validation_error=str(exc))
                else:
                    item.update(valid=False, complete=False, error=str(exc))
            else:
                item.update(id=profile.profile_id, valid=True, complete=True)
            profiles.append(item)
        return {"schema_version": "ovlab.training-profiles/v1", "profiles": profiles}

    @with_registry
    def train_ablate(self, suite, *, resolve=False, output=None, deployment=None, fit_action_normalization=False):
        from .training_ablations import TrainingAblation
        from .training_profiles import TrainingPlanner
        path = self._config_path(suite)
        ablation = TrainingAblation(path, config_root=self.config_root, fit_action_normalization=fit_action_normalization)
        kwargs = {}
        planner = None
        if resolve:
            planner = TrainingPlanner(self.repository_root, self._model_data_root())
            gpu_count = self.environment.get("OVLAB_AVAILABLE_GPU_COUNT")
            vram = self.environment.get("OVLAB_AVAILABLE_VRAM_GIB")
            kwargs = {
                "available_gpu_count": None if gpu_count is None else int(gpu_count),
                "available_vram_gib": None if vram is None else float(vram),
                "image_identity": self.environment.get("OVLAB_TRAINING_IMAGE_DIGEST", "unavailable"),
            }
        plan = ablation.plan(planner, **kwargs)
        if deployment is not None:
            return ablation.run(Path(output), deployment, plan=plan)
        return ablation.materialize(Path(output), plan=plan) if output is not None else plan

    @with_registry
    @planning_sources()
    def train_validate(self, profile, *, fit_action_normalization=False):
        from ovlab_core.artifact_identity import identity
        path, parsed = self._training_profile(profile)
        from .training_profiles import with_fitted_action_normalization
        parsed = with_fitted_action_normalization(parsed, fit_action_normalization)
        return {
            "schema_version": "ovlab.training-validation/v1",
            "valid": True,
            "profile_id": parsed.profile_id,
            "normalized_profile_id": identity("training-profile", parsed.document, 32),
            "source": str(path),
            "model_initialized": False,
            "network_used": False,
        }

    @with_registry
    @planning_sources()
    def train_plan(self, profile, *, allow_dataset_download=False, fit_action_normalization=False):
        from .training_profiles import TrainingPlanner, with_fitted_action_normalization
        _, parsed = self._training_profile(profile)
        parsed = with_fitted_action_normalization(parsed, fit_action_normalization)
        gpu_count = self.environment.get("OVLAB_AVAILABLE_GPU_COUNT")
        vram = self.environment.get("OVLAB_AVAILABLE_VRAM_GIB")
        return TrainingPlanner(self.repository_root, self._model_data_root()).plan(
            parsed,
            allow_dataset_download=allow_dataset_download,
            available_gpu_count=None if gpu_count is None else int(gpu_count),
            available_vram_gib=None if vram is None else float(vram),
            image_identity=self.environment.get("OVLAB_TRAINING_IMAGE_DIGEST", "unavailable"),
        )

    def train_inspect(self, run_id):
        from .training_runs import TrainingRunStore
        resolved = self._training_run(run_id)
        return TrainingRunStore(self._model_data_root(), training_runs_root=resolved.path.parent).inspect(resolved.run_id)

    def train_status(self, run_id):
        inspected = self.train_inspect(run_id)
        return {"schema_version": "ovlab.training-status/v1", "run_id": inspected["run_id"], **inspected["result"]}

    @with_registry
    def train_verify(self, run_id):
        from .training_runs import TrainingRunStore
        resolved = self._training_run(run_id)
        return TrainingRunStore(self._model_data_root(), training_runs_root=resolved.path.parent).verify(resolved.run_id)

    def train_report(self, run_id, *, verify=False, build_id=None, config=None):
        from .report_services import ReportService
        selected = self._training_run(run_id)
        service = ReportService(self)
        if verify:
            return service.verify(category="train", kind="html", name=selected.run_id,
                                  build_id=build_id, run_path=selected.path)
        return service.publish_run(selected.path, category="train", config=config)

    def checkpoint_list(self):
        from .training_runs import CheckpointBundleStore
        return {"schema_version": "ovlab.checkpoint-list/v1", "checkpoints": CheckpointBundleStore(self._model_data_root()).list()}

    @with_registry
    def checkpoint_registry_list(self, *, online=False, profile=None):
        from .checkpoint_catalog import registry_checkpoints
        from .checkpointing import registered_checkpoint_catalog
        registry = registered_checkpoint_catalog(self.repository_root)
        return registry_checkpoints(registry, environment=self.environment,
                                    model_data_root=self._model_data_root(), online=online,
                                    profile=profile)

    def checkpoint_inspect(self, checkpoint_id):
        from .training_runs import CheckpointBundleStore
        return CheckpointBundleStore(self._model_data_root()).inspect(checkpoint_id)

    @with_registry
    def checkpoint_verify(self, checkpoint_id):
        from .training_runs import CheckpointBundleStore
        return CheckpointBundleStore(self._model_data_root()).verify(checkpoint_id)
